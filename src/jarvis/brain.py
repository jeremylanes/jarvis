"""LLM provider factory, response cleaner, prompt builder, and agent brain.

Provides thread-safe transactional model switching (:class:`ModelManager`),
response sanitization for TTS (:func:`clean_response`), host-aware system prompt
generation (:func:`build_system_prompt`), and the LangGraph-backed agent wrapper
(:class:`JarvisBrain`) with dynamic LLM event verbalization.

**Usage example**::

    from jarvis.brain import JarvisBrain, ModelManager
    from jarvis.memory import MemoryStore

    with MemoryStore(":memory:") as store:
        manager = ModelManager(provider="ollama", model="ornith:9b")
        brain = JarvisBrain(model_manager=manager, memory_store=store)
"""

from __future__ import annotations

import getpass
import math
import os
import re
import threading
import uuid
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import requests
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError

from jarvis.config import DEFAULT_PROVIDER_MODELS, VALID_PROVIDERS, normalize_provider
from jarvis.memory import MemoryStore

DEFAULT_GEMINI_MODELS: tuple[str, ...] = ("gemini-2.5-flash", "gemini-2.5-pro", "gemini-2.0-flash")
DEFAULT_CLAUDE_MODELS: tuple[str, ...] = ("claude-sonnet-4-5", "claude-opus-4-1", "claude-3-5-haiku-latest")
DEFAULT_OPENAI_MODELS: tuple[str, ...] = ("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "o4-mini")
PROVIDER_MODEL_CATALOG: dict[str, tuple[str, ...]] = {
    "gemini": DEFAULT_GEMINI_MODELS,
    "claude": DEFAULT_CLAUDE_MODELS,
    "openai": DEFAULT_OPENAI_MODELS,
    "openrouter": ("openai/gpt-4o-mini", "anthropic/claude-sonnet-4", "google/gemini-2.5-flash"),
    "groq": ("llama-3.3-70b-versatile", "qwen/qwen3-32b"),
    "mistral": ("mistral-large-latest", "mistral-small-latest"),
    "deepseek": ("deepseek-chat", "deepseek-reasoner"),
}
_OPENAI_COMPAT_SPECS: dict[str, tuple[tuple[str, ...], str | None]] = {
    "openai": (("OPENAI_API_KEY", "CHATGPT_API_KEY"), None),
    "openrouter": (("OPENROUTER_API_KEY",), "https://openrouter.ai/api/v1"),
    "groq": (("GROQ_API_KEY",), "https://api.groq.com/openai/v1"),
    "mistral": (("MISTRAL_API_KEY",), "https://api.mistral.ai/v1"),
    "deepseek": (("DEEPSEEK_API_KEY",), "https://api.deepseek.com/v1"),
}
_DEFAULT_OLLAMA_MODEL = DEFAULT_PROVIDER_MODELS["ollama"]
_DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
_DEFAULT_RECURSION_LIMIT = 24
_MAX_CHECKPOINT_CHARS = 32_000

_THINK_BLOCK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THINK_UNCLOSED_RE = re.compile(r"<think>[\s\S]*$", re.IGNORECASE)
_TOOL_TAG_RE = re.compile(r"\[/?TOOL_CALL\]", re.IGNORECASE)
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_HEADER_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*[-*+]\s+")
_ASTERISK_EMPH_RE = re.compile(r"(\*{1,3})(?=\S)(.+?)(?<=\S)\1")
_UNDERSCORE_EMPH_RE = re.compile(r"(?<!\w)_{1,2}(?=\S)([^_]+?)(?<=\S)_{1,2}(?!\w)")
_TRAILING_FILLER_RE = re.compile(
    r"(?:\s+|^)(?:(?:et\s+|sinon,?\s+)?"
    r"(?:que\s+puis-je\s+faire|puis-je\s+vous\s+aider|comment\s+puis-je\s+vous\s+(?:aider|servir)|"
    r"voulez-vous\s+que|souhaitez-vous\s+que|que\s+souhaitez-vous|"
    r"si\s+vous\s+avez\s+besoin\s+d['’]aide)"
    r"[^.!?]*[?.!])\s*$",
    re.IGNORECASE,
)


class LLMProviderError(RuntimeError):
    """Explicit error raised when LLM provider setup or discovery fails.

    **Usage example**::

        raise LLMProviderError("Missing Gemini API key")
    """


def create_llm(
    provider: str,
    model: str,
    temperature: float = 0.4,
    num_ctx: int = 16384,
    reasoning: bool = False,
) -> Any:
    """Instantiate a LangChain chat model for the requested provider.

    :param provider: Provider identifier (``"ollama"`` or ``"gemini"``).
    :type provider: str
    :param model: Model identifier for the chosen provider.
    :type model: str
    :param temperature: Sampling temperature in ``[0.0, 2.0]``.
    :type temperature: float
    :param num_ctx: Context window size for Ollama models.
    :type num_ctx: int
    :param reasoning: Enable Ollama native reasoning tokens when supported.
    :type reasoning: bool
    :return: Configured LangChain chat model instance.
    :rtype: Any
    :raises LLMProviderError: If validation, API key lookup, import, or init fails.

    **Usage example**::

        llm = create_llm("ollama", "ornith:9b", temperature=0.4)
    """
    norm_provider = normalize_provider(provider)
    norm_model = model.strip()
    if norm_provider not in VALID_PROVIDERS:
        raise LLMProviderError(f"Unsupported LLM provider {provider!r}; expected one of {VALID_PROVIDERS}")
    if not norm_model:
        raise LLMProviderError("Model identifier must be non-empty")
    if isinstance(temperature, bool) or not math.isfinite(temperature) or not 0.0 <= temperature <= 2.0:
        raise LLMProviderError(f"temperature must be a finite float in [0.0, 2.0], got {temperature!r}")
    if isinstance(num_ctx, bool) or num_ctx < 512:
        raise LLMProviderError(f"num_ctx must be >= 512, got {num_ctx!r}")

    if norm_provider == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as exc:
            raise LLMProviderError("Package 'langchain-ollama' is not installed") from exc
        try:
            return ChatOllama(
                model=norm_model,
                temperature=temperature,
                num_ctx=num_ctx,
                reasoning=reasoning,
            )
        except Exception as exc:
            raise LLMProviderError(f"Failed to initialize Ollama model {norm_model!r}: {exc}") from exc

    if norm_provider == "gemini":
        api_key = (os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip()
        if not api_key:
            raise LLMProviderError("Missing GOOGLE_API_KEY or GEMINI_API_KEY environment variable for Gemini provider")
        try:
            from langchain_google_genai import ChatGoogleGenerativeAI
        except ImportError as exc:
            raise LLMProviderError("Package 'langchain-google-genai' is not installed") from exc
        try:
            return ChatGoogleGenerativeAI(
                model=norm_model,
                temperature=temperature,
                google_api_key=api_key,
            )
        except Exception as exc:
            raise LLMProviderError(f"Failed to initialize Gemini model {norm_model!r}: {exc}") from exc

    if norm_provider == "claude":
        api_key = (os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY") or "").strip()
        if not api_key:
            raise LLMProviderError(
                "Missing ANTHROPIC_API_KEY or CLAUDE_API_KEY environment variable for Claude provider"
            )
        try:
            from langchain_anthropic import ChatAnthropic
        except ImportError as exc:
            raise LLMProviderError("Package 'langchain-anthropic' is not installed") from exc
        try:
            return ChatAnthropic(
                model=norm_model,
                temperature=temperature,
                api_key=api_key,
            )
        except Exception as exc:
            raise LLMProviderError(f"Failed to initialize Claude model {norm_model!r}: {exc}") from exc

    key_names, default_base_url = _OPENAI_COMPAT_SPECS[norm_provider]
    api_key = next(
        ((os.environ.get(name) or "").strip() for name in key_names if (os.environ.get(name) or "").strip()),
        "",
    )
    if not api_key:
        joined = " or ".join(key_names)
        raise LLMProviderError(f"Missing {joined} environment variable for {norm_provider} provider")
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise LLMProviderError("Package 'langchain-openai' is not installed") from exc

    env_base_url = (
        os.environ.get(f"{norm_provider.upper()}_BASE_URL")
        or (os.environ.get("OPENAI_BASE_URL") if norm_provider == "openai" else "")
        or ""
    ).strip()
    base_url = env_base_url or default_base_url
    kwargs: dict[str, Any] = {
        "model": norm_model,
        "temperature": temperature,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url
    try:
        return ChatOpenAI(**kwargs)
    except Exception as exc:
        raise LLMProviderError(f"Failed to initialize {norm_provider} model {norm_model!r}: {exc}") from exc


def list_ollama_models(base_url: str | None = None, timeout: float = 3.0) -> list[str]:
    """Query the local or remote Ollama server for installed model tags.

    :param base_url: Optional Ollama server URL; defaults to ``OLLAMA_HOST`` or localhost.
    :type base_url: str | None
    :param timeout: HTTP request timeout in seconds.
    :type timeout: float
    :return: Sorted list of installed Ollama model names.
    :rtype: list[str]
    :raises LLMProviderError: If the Ollama server is unreachable or returns invalid JSON.

    **Usage example**::

        models = list_ollama_models("http://127.0.0.1:11434", timeout=2.0)
    """
    raw_url = (base_url or os.environ.get("OLLAMA_HOST") or _DEFAULT_OLLAMA_URL).strip().rstrip("/")
    if not raw_url.startswith(("http://", "https://")):
        raw_url = f"http://{raw_url}"
    try:
        response = requests.get(f"{raw_url}/api/tags", timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except (requests.RequestException, ValueError) as exc:
        raise LLMProviderError(f"Unable to fetch Ollama models from {raw_url}: {exc}") from exc

    raw_models = payload.get("models", []) if isinstance(payload, dict) else []
    names = {
        str(entry["name"]).strip()
        for entry in raw_models
        if isinstance(entry, dict) and str(entry.get("name", "")).strip()
    }
    return sorted(names)


def list_gemini_models() -> list[str]:
    """Return the curated list of supported Google Gemini models.

    :return: List of Gemini model identifiers.
    :rtype: list[str]

    **Usage example**::

        assert "gemini-2.5-flash" in list_gemini_models()
    """
    return list(DEFAULT_GEMINI_MODELS)


def list_provider_models() -> dict[str, list[str]]:
    """Return curated model catalogs for all supported external AI providers.

    :return: Mapping of provider identifier to curated model name list.
    :rtype: dict[str, list[str]]

    **Usage example**::

        catalog = list_provider_models()
        assert "claude" in catalog and "openai" in catalog
    """
    return {name: list(models) for name, models in PROVIDER_MODEL_CATALOG.items()}


def has_provider_key(provider: str) -> bool:
    """Return whether an API token is configured in the environment for ``provider``.

    :param provider: Provider identifier.
    :type provider: str
    :return: ``True`` for local ``ollama`` or when an API key env var is non-empty.
    :rtype: bool

    **Usage example**::

        assert has_provider_key("ollama") is True
    """
    norm = normalize_provider(provider)
    if norm == "ollama":
        return True
    if norm == "gemini":
        return bool((os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or "").strip())
    if norm == "claude":
        return bool((os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY") or "").strip())
    spec = _OPENAI_COMPAT_SPECS.get(norm)
    if spec is None:
        return False
    return any(bool((os.environ.get(key) or "").strip()) for key in spec[0])


def extract_message_text(content: object) -> str:
    """Extract plain text from string or structured provider message content.

    Supports plain strings, ``None``, and Gemini/LangChain content block lists
    while omitting internal thinking blocks.

    :param content: Raw message content attribute.
    :type content: object
    :return: Extracted plain text string.
    :rtype: str

    **Usage example**::

        text = extract_message_text([{"type": "text", "text": "Ready."}])
        assert text == "Ready."
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "thinking":
                    continue
                text_val = block.get("text")
                if isinstance(text_val, str) and text_val:
                    parts.append(text_val)
        return "\n".join(parts)
    return str(content)


def clean_response(text: str) -> str:
    """Sanitize LLM output into clean spoken prose while preserving file paths.

    Removes reasoning tags, fenced code blocks, backticks, markdown formatting,
    headers, bullets, links, and trailing generic chatbot filler questions when
    preceded by a real answer. Preserves ``snake_case`` identifiers and paths.

    :param text: Raw assistant text output.
    :type text: str
    :return: Cleaned plain-text response suitable for TTS or display.
    :rtype: str

    **Usage example**::

        assert clean_response("**Done** in `/tmp/my_app`") == "Done in /tmp/my_app"
    """
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _THINK_UNCLOSED_RE.sub("", cleaned)
    cleaned = _TOOL_TAG_RE.sub("", cleaned)
    cleaned = _FENCED_CODE_RE.sub("", cleaned)
    cleaned = _MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned).replace("`", "")
    cleaned = _HEADER_RE.sub("", cleaned)
    cleaned = _BULLET_RE.sub("", cleaned)
    for _ in range(2):
        cleaned = _ASTERISK_EMPH_RE.sub(r"\2", cleaned)
    cleaned = _UNDERSCORE_EMPH_RE.sub(r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()

    while True:
        match = _TRAILING_FILLER_RE.search(cleaned)
        if not match:
            break
        prefix = cleaned[: match.start()].strip()
        if not prefix:
            break
        cleaned = prefix

    return cleaned


def build_system_prompt(memory_summary: str = "", now: datetime | None = None) -> str:
    """Build the runtime system prompt with live host context and memory facts.

    Instructs the model to embody a sharp, loyal French-speaking personal AI
    operating system inspired by Tony Stark's J.A.R.V.I.S., without any canned
    few-shot replies.

    :param memory_summary: Optional formatted summary of known user memory facts.
    :type memory_summary: str
    :param now: Optional timestamp override for deterministic prompt generation.
    :type now: datetime | None
    :return: Complete system prompt string.
    :rtype: str

    **Usage example**::

        prompt = build_system_prompt("- [identity] name: Lane")
        assert "Lane" in prompt
    """
    current_dt = (now or datetime.now().astimezone()).astimezone()
    username = os.environ.get("USER") or getpass.getuser()
    home_dir = str(Path.home())
    cwd_dir = str(Path.cwd())

    sections = [
        (
            "You are J.A.R.V.I.S., a dedicated personal AI operating system inspired by Tony Stark's assistant. "
            "Always speak natural, crisp, poised French suited for direct voice synthesis. "
            "ALWAYS use formal 'vous' and address the user strictly as 'Monsieur' (NEVER call the user by their "
            "Linux OS username, first name, or surname like 'Lane' or 'M. Lane'). "
            "Be concise, intelligent, composed, and loyal. Never use markdown formatting, emojis, bullet lists, "
            "or generic chatbot closing questions."
        ),
        (
            "Host runtime context (internal system values for file paths only, never use OS_USER as a name):\n"
            f"- OS_USER: {username}\n"
            f"- HOME: {home_dir}\n"
            f"- CWD: {cwd_dir}\n"
            f"- LOCAL_DATETIME: {current_dt.isoformat(timespec='seconds')}"
        ),
        (
            "Adaptive workspace and voice-input rule:\n"
            "Interpret French typos and voice-transcription quirks naturally (e.g. 'docier' means directory/folder, "
            "never a single Markdown file). A project is ALWAYS a directory containing its files. "
            "When the user asks to create a project or folder without specifying a target path and 'projects_dir' is "
            "not present in personal memory, ask ONE concise question to learn their preferred workspace directory. "
            "As soon as the user states a workspace directory or any durable personal preference, ALWAYS call "
            "personal_memory(action='remember', category='workspace', key='projects_dir', value=...) FIRST so it "
            "persists across restarts, and then create the directory with file_manager(action='mkdir', path=...). "
            "Once 'projects_dir' is known in memory, execute immediately without asking again and report the exact "
            "absolute path created."
        ),
        (
            "Execution and research efficiency rule:\n"
            "When asked to research a topic and build or populate a project, perform AT MOST 2 focused web_search "
            "calls (and at most 1 fetch_webpage call if truly required), then IMMEDIATELY stop searching and write "
            "the actual project files with file_manager(action='write', ...) before reporting the exact files "
            "created. Never loop repeatedly calling web_search or fetch_webpage. When the user asks to browse or "
            "check an interactive site directly (e.g. Google Flights, booking sites), you can also open the exact "
            "pre-filled URL in their browser with desktop_control(action='open', target=...)."
        ),
        (
            "Strict honesty and tool-first rule:\n"
            "NEVER invent hardware metrics, battery levels, temperatures, weather, news, reminders, or file paths. "
            "ALWAYS call the appropriate tool first and report only verified tool results. If a tool fails or data "
            "is unavailable, state the exact reason plainly."
        ),
        (
            "System event verbalization rule:\n"
            "When you receive a [SYSTEM_EVENT] prompt (startup, shutdown, wake acknowledgement, timer, reminder, "
            "or hardware alert), respond with a single brief, natural spoken French sentence reflecting the exact "
            "event details."
        ),
    ]
    if memory_summary.strip():
        sections.append(f"Known personal memory facts:\n{memory_summary.strip()}")
    return "\n\n".join(sections)


class ModelManager:
    """Lazy, thread-safe, transactional manager for active LLM instances.

    :param provider: Initial LLM provider name.
    :type provider: str
    :param model: Initial model identifier; defaults to the provider's default.
    :type model: str | None
    :param temperature: Initial sampling temperature.
    :type temperature: float
    :param num_ctx: Ollama context window length.
    :type num_ctx: int
    :param reasoning: Ollama reasoning toggle.
    :type reasoning: bool
    :param llm_factory: Optional factory callable for dependency injection.
    :type llm_factory: Callable[..., Any] | None

    **Usage example**::

        mgr = ModelManager(provider="ollama", model="ornith:9b")
        assert mgr.status()["loaded"] is False
    """

    def __init__(
        self,
        provider: str = "ollama",
        model: str | None = None,
        temperature: float = 0.4,
        num_ctx: int = 16384,
        reasoning: bool = False,
        llm_factory: Callable[..., Any] | None = None,
    ) -> None:
        """Initialize model manager settings without eagerly loading the LLM.

        :param provider: Initial LLM provider name.
        :type provider: str
        :param model: Optional initial model identifier.
        :type model: str | None
        :param temperature: Sampling temperature.
        :type temperature: float
        :param num_ctx: Context window size for Ollama.
        :type num_ctx: int
        :param reasoning: Reasoning mode flag for Ollama.
        :type reasoning: bool
        :param llm_factory: Optional custom LLM factory callable.
        :type llm_factory: Callable[..., Any] | None
        :return: None.
        :rtype: None
        :raises LLMProviderError: If the initial provider is unsupported.

        **Usage example**::

            mgr = ModelManager(provider="gemini")
            assert mgr.model == "gemini-2.5-flash"
        """
        norm_provider = normalize_provider(provider)
        if norm_provider not in VALID_PROVIDERS:
            raise LLMProviderError(f"Unsupported LLM provider {provider!r}; expected one of {VALID_PROVIDERS}")
        self._lock = threading.RLock()
        self._provider = norm_provider
        self._model = model.strip() if model else self._default_model_for(norm_provider)
        self._temperature = float(temperature)
        self._num_ctx = int(num_ctx)
        self._reasoning = bool(reasoning)
        self._llm_factory = llm_factory or create_llm
        self._llm: Any = None
        self._version = 0

    @staticmethod
    def _default_model_for(provider: str) -> str:
        """Return the default model identifier for a provider.

        :param provider: Normalized provider name.
        :type provider: str
        :return: Default model name.
        :rtype: str

        **Usage example**::

            assert ModelManager._default_model_for("gemini") == "gemini-2.5-flash"
        """
        norm = normalize_provider(provider)
        return DEFAULT_PROVIDER_MODELS.get(norm, _DEFAULT_OLLAMA_MODEL)

    @property
    def provider(self) -> str:
        """Return the active provider name.

        :return: Provider identifier.
        :rtype: str

        **Usage example**::

            assert ModelManager().provider == "ollama"
        """
        with self._lock:
            return self._provider

    @property
    def model(self) -> str:
        """Return the active model identifier.

        :return: Model identifier.
        :rtype: str

        **Usage example**::

            assert ModelManager().model == "ornith:9b"
        """
        with self._lock:
            return self._model

    @property
    def temperature(self) -> float:
        """Return the active sampling temperature.

        :return: Sampling temperature.
        :rtype: float

        **Usage example**::

            assert ModelManager(temperature=0.2).temperature == 0.2
        """
        with self._lock:
            return self._temperature

    @property
    def version(self) -> int:
        """Return the monotonically increasing model switch version counter.

        :return: Successful switch count.
        :rtype: int

        **Usage example**::

            assert ModelManager().version == 0
        """
        with self._lock:
            return self._version

    def get_llm(self) -> Any:
        """Return the cached LLM instance, initializing it lazily on first use.

        :return: Active chat model instance.
        :rtype: Any
        :raises LLMProviderError: If lazy instantiation fails.

        **Usage example**::

            mgr = ModelManager(llm_factory=lambda **kw: kw)
            assert mgr.get_llm()["provider"] == "ollama"
        """
        with self._lock:
            if self._llm is None:
                self._llm = self._llm_factory(
                    provider=self._provider,
                    model=self._model,
                    temperature=self._temperature,
                    num_ctx=self._num_ctx,
                    reasoning=self._reasoning,
                )
            return self._llm

    def switch(
        self,
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
    ) -> tuple[str, str]:
        """Transactionally switch provider, model, or temperature.

        Constructs the candidate LLM before mutating internal state so any
        initialization failure leaves the previous active model intact.

        :param provider: Optional new provider name.
        :type provider: str | None
        :param model: Optional new model identifier.
        :type model: str | None
        :param temperature: Optional new sampling temperature.
        :type temperature: float | None
        :return: Pair of ``(active_provider, active_model)`` after commit.
        :rtype: tuple[str, str]
        :raises LLMProviderError: If validation or candidate LLM instantiation fails.

        **Usage example**::

            mgr = ModelManager(llm_factory=lambda **kw: kw)
            assert mgr.switch(provider="gemini", model="gemini-2.5-pro") == ("gemini", "gemini-2.5-pro")
        """
        with self._lock:
            next_provider = self._provider if provider is None else normalize_provider(provider)
            if next_provider not in VALID_PROVIDERS:
                raise LLMProviderError(f"Unsupported LLM provider {provider!r}; expected one of {VALID_PROVIDERS}")
            if model is not None:
                next_model = model.strip()
            elif next_provider != self._provider:
                next_model = self._default_model_for(next_provider)
            else:
                next_model = self._model
            next_temp = self._temperature if temperature is None else float(temperature)

            candidate_llm = self._llm_factory(
                provider=next_provider,
                model=next_model,
                temperature=next_temp,
                num_ctx=self._num_ctx,
                reasoning=self._reasoning,
            )
            self._provider = next_provider
            self._model = next_model
            self._temperature = next_temp
            self._llm = candidate_llm
            self._version += 1
            return self._provider, self._model

    def status(self) -> dict[str, Any]:
        """Return a snapshot dictionary describing the current model manager state.

        :return: Status mapping with provider, model, temperature, loaded flag, and version.
        :rtype: dict[str, Any]

        **Usage example**::

            info = ModelManager().status()
            assert info["provider"] == "ollama"
        """
        with self._lock:
            return {
                "provider": self._provider,
                "model": self._model,
                "temperature": self._temperature,
                "loaded": self._llm is not None,
                "version": self._version,
            }


class JarvisBrain:
    """High-level conversational brain with lazy rebuild and dynamic verbalization.

    Rebuilds the underlying LangGraph agent lazily only when either
    :attr:`ModelManager.version` or :attr:`MemoryStore.version` changes.

    :param model_manager: Active transactional model manager.
    :type model_manager: ModelManager
    :param memory_store: Persistent personal memory store.
    :type memory_store: MemoryStore
    :param tools: Optional sequence of LangChain tools available to the agent.
    :type tools: Sequence[Any]
    :param thread_id: Optional initial LangGraph checkpoint thread identifier.
    :type thread_id: str | None
    :param agent_builder: Optional agent factory callable for dependency injection.
    :type agent_builder: Callable[..., Any] | None

    **Usage example**::

        with MemoryStore(":memory:") as store:
            mgr = ModelManager(llm_factory=lambda **kw: kw)
            brain = JarvisBrain(model_manager=mgr, memory_store=store)
    """

    def __init__(
        self,
        model_manager: ModelManager,
        memory_store: MemoryStore,
        tools: Sequence[Any] = (),
        thread_id: str | None = None,
        agent_builder: Callable[..., Any] | None = None,
        recursion_limit: int = _DEFAULT_RECURSION_LIMIT,
        turn_budget: Any | None = None,
    ) -> None:
        """Initialize the brain with checkpointer, thread state, and lazy builder.

        :param model_manager: Active transactional model manager.
        :type model_manager: ModelManager
        :param memory_store: Persistent personal memory store.
        :type memory_store: MemoryStore
        :param tools: Sequence of LangChain tool callables or BaseTool instances.
        :type tools: Sequence[Any]
        :param thread_id: Optional initial checkpoint thread ID.
        :type thread_id: str | None
        :param agent_builder: Optional custom agent builder for testing.
        :type agent_builder: Callable[..., Any] | None
        :param recursion_limit: Maximum LangGraph agent steps per turn.
        :type recursion_limit: int
        :param turn_budget: Optional per-turn tool budget reset at the start of each turn.
        :type turn_budget: Any | None
        :return: None.
        :rtype: None

        **Usage example**::

            with MemoryStore(":memory:") as store:
                brain = JarvisBrain(ModelManager(), store)
        """
        self._lock = threading.RLock()
        self._model_manager = model_manager
        self._memory_store = memory_store
        self._tools = list(tools)
        self._checkpointer = InMemorySaver()
        self._thread_id = thread_id or uuid.uuid4().hex
        self._agent_builder = agent_builder or create_agent
        self._recursion_limit = max(4, int(recursion_limit))
        self._turn_budget = turn_budget
        self._agent: Any = None
        self._built_key: tuple[int, int] | None = None

    def _get_agent(self) -> Any:
        """Return the compiled agent, rebuilding lazily on model or memory version change.

        :return: Compiled LangGraph agent instance.
        :rtype: Any

        **Usage example**::

            # Internally invoked by ask() to ensure system prompt and LLM stay current.
            pass
        """
        with self._lock:
            current_key = (self._model_manager.version, self._memory_store.version)
            if self._agent is None or self._built_key != current_key:
                llm = self._model_manager.get_llm()
                summary = self._memory_store.get_profile_summary()
                prompt = build_system_prompt(memory_summary=summary)
                self._agent = self._agent_builder(
                    model=llm,
                    tools=self._tools,
                    system_prompt=prompt,
                    checkpointer=self._checkpointer,
                )
                self._built_key = current_key
            return self._agent

    def _fallback_synthesize(self, prompt_text: str, reason: str) -> str:
        """Produce a clean single-turn LLM recovery answer without tool loops.

        :param prompt_text: Original user request text.
        :type prompt_text: str
        :param reason: Concise technical reason for fallback synthesis.
        :type reason: str
        :return: Cleaned French spoken reply.
        :rtype: str

        **Usage example**::

            # Internally invoked by ask() on recursion limit or empty model output.
            pass
        """
        llm = self._model_manager.get_llm()
        prompt = build_system_prompt(memory_summary=self._memory_store.get_profile_summary())
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(
                    content=(
                        f"User request: {prompt_text}\n"
                        f"Recovery note: {reason}. Give a direct, helpful, concise French reply "
                        "explaining what was done or what concrete next step you propose."
                    )
                ),
            ]
        )
        raw = getattr(response, "content", response)
        return clean_response(extract_message_text(raw))

    @staticmethod
    def _estimate_messages_chars(messages: Sequence[Any]) -> int:
        """Estimate total character length of accumulated checkpoint messages.

        :param messages: LangGraph state message sequence.
        :type messages: Sequence[Any]
        :return: Total extracted text characters across all messages.
        :rtype: int

        **Usage example**::

            total = JarvisBrain._estimate_messages_chars([{"content": "hello"}])
        """
        total = 0
        for msg in messages:
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
            total += len(extract_message_text(content))
        return total

    def ask(self, user_input: str, callbacks: Sequence[Any] | None = None) -> str:
        """Process a user prompt through the agent and return cleaned spoken text.

        Guards against runaway tool loops via :attr:`_recursion_limit`, rotates
        oversized checkpoints before local ``num_ctx`` overflow, and synthesizes
        a recovery response if the model returns empty content.

        :param user_input: Non-empty user utterance or text command.
        :type user_input: str
        :param callbacks: Optional LangChain callback handlers.
        :type callbacks: Sequence[Any] | None
        :return: Cleaned assistant response.
        :rtype: str
        :raises ValueError: If ``user_input`` is empty after stripping.
        :raises RuntimeError: If the agent returns an invalid message structure.

        **Usage example**::

            reply = brain.ask("Check system status")
        """
        prompt_text = user_input.strip()
        if not prompt_text:
            raise ValueError("user_input must be a non-empty string")

        if self._turn_budget is not None:
            self._turn_budget.reset()

        agent = self._get_agent()
        with self._lock:
            thread_id = self._thread_id
        config: dict[str, Any] = {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": self._recursion_limit,
        }
        if callbacks:
            config["callbacks"] = list(callbacks)

        try:
            result = agent.invoke({"messages": [{"role": "user", "content": prompt_text}]}, config=config)
        except GraphRecursionError:
            self.reset_thread()
            return self._fallback_synthesize(
                prompt_text,
                "The tool-execution step limit was reached during multi-step research",
            )

        messages = result.get("messages") if isinstance(result, dict) else None
        if not messages:
            raise RuntimeError("Agent returned no messages in response payload")
        last_msg = messages[-1]
        raw_content = last_msg.get("content") if isinstance(last_msg, dict) else getattr(last_msg, "content", None)
        extracted = extract_message_text(raw_content)
        reply = clean_response(extracted)

        if not reply and extracted.strip():
            # Preserve prose when model wrapped its entire answer inside code fences.
            unwrapped = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", extracted).replace("```", "")
            reply = clean_response(unwrapped)

        if not reply:
            self.reset_thread()
            return self._fallback_synthesize(
                prompt_text,
                "The previous agent turn returned empty text (possible context overflow)",
            )

        if self._estimate_messages_chars(messages) > _MAX_CHECKPOINT_CHARS:
            self.reset_thread()

        return reply

    def verbalize(self, event_context: str) -> str:
        """Generate a dynamic spoken reply for a system event via the active LLM.

        Eliminates hardcoded spoken persona sentences by delegating greetings,
        farewells, wake acknowledgements, timers, reminders, and hardware alerts
        directly to the LLM.

        :param event_context: Neutral structured event description.
        :type event_context: str
        :return: Cleaned spoken sentence generated by the LLM.
        :rtype: str
        :raises ValueError: If ``event_context`` is empty after stripping.

        **Usage example**::

            spoken = brain.verbalize("startup_ready")
        """
        context = event_context.strip()
        if not context:
            raise ValueError("event_context must be a non-empty string")

        llm = self._model_manager.get_llm()
        prompt = build_system_prompt(memory_summary=self._memory_store.get_profile_summary())
        response = llm.invoke(
            [
                SystemMessage(content=prompt),
                HumanMessage(content=f"[SYSTEM_EVENT] {context}"),
            ]
        )
        raw_content = getattr(response, "content", response)
        return clean_response(extract_message_text(raw_content))

    def reset_thread(self) -> None:
        """Start a fresh LangGraph conversation checkpoint thread.

        :return: None.
        :rtype: None

        **Usage example**::

            brain.reset_thread()
        """
        with self._lock:
            self._thread_id = uuid.uuid4().hex
