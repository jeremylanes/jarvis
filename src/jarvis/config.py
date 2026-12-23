"""Configuration schema and environment/CLI loader for J.A.R.V.I.S.

Provides :class:`JarvisConfig` with strict validation and deterministic
precedence (CLI flags > ``JARVIS_*`` environment variables > defaults).

**Usage example**::

    from jarvis.config import JarvisConfig

    cfg = JarvisConfig.from_env_and_args(["--provider", "ollama", "--no-hud"])
    print(cfg.active_model())
"""

from __future__ import annotations

import argparse
import math
import os
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

VALID_PROVIDERS: tuple[str, ...] = (
    "ollama",
    "gemini",
    "claude",
    "openai",
    "openrouter",
    "groq",
    "mistral",
    "deepseek",
)
PROVIDER_ALIASES: dict[str, str] = {
    "anthropic": "claude",
    "chatgpt": "openai",
}
DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "ollama": "ornith:9b",
    "gemini": "gemini-2.5-flash",
    "claude": "claude-sonnet-4-5",
    "openai": "gpt-4o-mini",
    "openrouter": "openai/gpt-4o-mini",
    "groq": "llama-3.3-70b-versatile",
    "mistral": "mistral-large-latest",
    "deepseek": "deepseek-chat",
}
_AUTO_PROVIDER_ENV_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("gemini", ("GOOGLE_API_KEY", "GEMINI_API_KEY")),
    ("claude", ("ANTHROPIC_API_KEY", "CLAUDE_API_KEY")),
    ("openai", ("OPENAI_API_KEY", "CHATGPT_API_KEY")),
    ("openrouter", ("OPENROUTER_API_KEY",)),
    ("groq", ("GROQ_API_KEY",)),
    ("mistral", ("MISTRAL_API_KEY",)),
    ("deepseek", ("DEEPSEEK_API_KEY",)),
)
_TRUE_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})


def normalize_provider(raw: str) -> str:
    """Normalize a provider identifier and resolve friendly aliases.

    Maps ``"anthropic"`` to ``"claude"`` and ``"chatgpt"`` to ``"openai"``.

    :param raw: Raw provider name from CLI, environment, or tool argument.
    :type raw: str
    :return: Normalized canonical provider name.
    :rtype: str

    **Usage example**::

        assert normalize_provider("ChatGPT") == "openai"
        assert normalize_provider("anthropic") == "claude"
    """
    cleaned = raw.strip().lower()
    return PROVIDER_ALIASES.get(cleaned, cleaned)


def detect_provider_from_env(env: Mapping[str, str]) -> str:
    """Auto-select the first external provider with a configured token, or ``"ollama"``.

    :param env: Environment variable mapping.
    :type env: Mapping[str, str]
    :return: Canonical provider identifier.
    :rtype: str

    **Usage example**::

        assert detect_provider_from_env({"ANTHROPIC_API_KEY": "sk-ant-1"}) == "claude"
        assert detect_provider_from_env({}) == "ollama"
    """
    for provider_name, keys in _AUTO_PROVIDER_ENV_KEYS:
        if any((env.get(key) or "").strip() for key in keys):
            return provider_name
    return "ollama"


_SRC_DIR: Path = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_FILES: tuple[Path, ...] = (_SRC_DIR / ".env", _SRC_DIR.parent / ".env")


def load_env_file(
    path: Path | str,
    target_env: MutableMapping[str, str] | None = None,
) -> int:
    """Load ``KEY=VALUE`` pairs from a dotenv file without overwriting existing vars.

    Supports comments (``#``), optional leading ``export ``, and single or double
    quoted values with zero external dependencies.

    :param path: Path to the dotenv file.
    :type path: Path | str
    :param target_env: Target environment mapping (defaults to :data:`os.environ`).
    :type target_env: MutableMapping[str, str] | None
    :return: Number of newly populated environment variables.
    :rtype: int

    **Usage example**::

        loaded = load_env_file("src/.env.example", target_env={})
    """
    env_path = Path(path).expanduser()
    if not env_path.is_file():
        return 0
    dest: MutableMapping[str, str] = os.environ if target_env is None else target_env
    count = 0
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        val = raw_val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
            val = val[1:-1]
        if key not in dest and val != "":
            dest[key] = val
            count += 1
    return count


def _load_default_env_files() -> None:
    """Load default local dotenv files into :data:`os.environ` at runtime.

    Checks ``src/.env`` first, then the repository root ``.env``, without
    overriding variables already present in the shell environment.

    :return: None.
    :rtype: None

    **Usage example**::

        _load_default_env_files()
    """
    for candidate in _DEFAULT_ENV_FILES:
        load_env_file(candidate)


def _parse_bool(raw: str, name: str) -> bool:
    """Parse a strict boolean string from an environment variable.

    :param raw: Raw string value to parse.
    :type raw: str
    :param name: Variable name used in error reporting.
    :type name: str
    :return: Parsed boolean value.
    :rtype: bool
    :raises ValueError: If the string is not a recognized boolean token.

    **Usage example**::

        assert _parse_bool("true", "JARVIS_TEXT_ONLY") is True
    """
    normalized = raw.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise ValueError(f"Invalid boolean value for {name}: {raw!r}")


def _parse_float(raw: str, name: str) -> float:
    """Parse a finite floating-point string from an environment variable.

    :param raw: Raw numeric string.
    :type raw: str
    :param name: Variable name used in error reporting.
    :type name: str
    :return: Parsed finite floating-point value.
    :rtype: float
    :raises ValueError: If parsing fails or the result is non-finite.

    **Usage example**::

        assert _parse_float("0.4", "JARVIS_TEMPERATURE") == 0.4
    """
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid float value for {name}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"Non-finite float value for {name}: {raw!r}")
    return value


def _parse_int(raw: str, name: str) -> int:
    """Parse an integer string from an environment variable.

    :param raw: Raw integer string.
    :type raw: str
    :param name: Variable name used in error reporting.
    :type name: str
    :return: Parsed integer value.
    :rtype: int
    :raises ValueError: If parsing fails.

    **Usage example**::

        assert _parse_int("30", "JARVIS_MAX_HISTORY") == 30
    """
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Invalid integer value for {name}: {raw!r}") from exc


def _build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for :class:`JarvisConfig`.

    :return: Configured argument parser.
    :rtype: argparse.ArgumentParser

    **Usage example**::

        parser = _build_arg_parser()
        ns = parser.parse_args(["--no-hud"])
    """
    provider_choices = (*VALID_PROVIDERS, *PROVIDER_ALIASES.keys(), "auto")
    parser = argparse.ArgumentParser(prog="jarvis", description="J.A.R.V.I.S. personal AI assistant")
    parser.add_argument("--provider", choices=provider_choices, default=None, help="Active LLM provider")
    parser.add_argument("--model", default=None, help="Model name for the active provider")
    parser.add_argument("--temperature", type=float, default=None, help="LLM sampling temperature (0.0-2.0)")
    parser.add_argument("--wake-word", default=None, help="Primary wake word phrase")
    wake_group = parser.add_mutually_exclusive_group()
    wake_group.add_argument(
        "--wake-word-enabled",
        dest="wake_word_enabled",
        action="store_true",
        default=None,
        help="Require wake word before listening",
    )
    wake_group.add_argument(
        "--no-wake-word",
        dest="wake_word_enabled",
        action="store_false",
        default=None,
        help="Disable wake word gating",
    )
    parser.add_argument("--active-window", type=float, default=None, help="Active listening window in seconds")
    parser.add_argument("--whisper-model", default=None, help="Whisper STT model identifier")
    parser.add_argument("--whisper-device", default=None, help="Whisper compute device (e.g. cpu, cuda)")
    parser.add_argument("--no-hud", dest="no_hud", action="store_true", default=False, help="Disable holographic HUD")
    parser.add_argument(
        "--no-watchdog",
        dest="no_watchdog",
        action="store_true",
        default=False,
        help="Disable proactive hardware watchdog",
    )
    parser.add_argument("--text-only", dest="text_only", action="store_true", default=False, help="Run in text mode")
    parser.add_argument("--db-path", default=None, help="Path to SQLite database file")
    parser.add_argument("--notes-path", default=None, help="Path to JSON notes file")
    parser.add_argument("--max-history", type=int, default=None, help="Maximum conversation history messages")
    parser.add_argument(
        "--reasoning",
        dest="reasoning",
        action="store_true",
        default=False,
        help="Enable Ollama native reasoning mode",
    )
    return parser


@dataclass
class JarvisConfig:
    """Validated runtime configuration for J.A.R.V.I.S.

    :param provider: Active LLM provider (``"ollama"`` or ``"gemini"``).
    :type provider: str
    :param ollama_model: Default model identifier for Ollama.
    :type ollama_model: str
    :param gemini_model: Default model identifier for Gemini.
    :type gemini_model: str
    :param temperature: Sampling temperature in ``[0.0, 2.0]``.
    :type temperature: float
    :param ollama_num_ctx: Context window size for Ollama models.
    :type ollama_num_ctx: int
    :param ollama_reasoning: Enable Ollama native reasoning tokens when supported.
    :type ollama_reasoning: bool
    :param wake_word: Primary wake phrase.
    :type wake_word: str
    :param wake_words: List of accepted wake phrases.
    :type wake_words: list[str]
    :param wake_word_enabled: Whether wake-word gating is active.
    :type wake_word_enabled: bool
    :param active_window_seconds: Follow-up active conversation window in seconds.
    :type active_window_seconds: float
    :param whisper_model: Whisper transcription model name.
    :type whisper_model: str
    :param whisper_device: Device used for Whisper inference.
    :type whisper_device: str
    :param enable_hud: Whether to launch the desktop holographic HUD.
    :type enable_hud: bool
    :param enable_watchdog: Whether to run the hardware watchdog monitor.
    :type enable_watchdog: bool
    :param text_only: Run without audio capture/playback.
    :type text_only: bool
    :param db_path: SQLite database path for memory, history, and schedules.
    :type db_path: Path
    :param notes_path: Path to user notes JSON store.
    :type notes_path: Path
    :param max_history_messages: Maximum sliding-window messages retained.
    :type max_history_messages: int

    **Usage example**::

        cfg = JarvisConfig(provider="ollama", temperature=0.3)
        cfg.validate()
    """

    provider: str = "ollama"
    ollama_model: str = DEFAULT_PROVIDER_MODELS["ollama"]
    gemini_model: str = DEFAULT_PROVIDER_MODELS["gemini"]
    claude_model: str = DEFAULT_PROVIDER_MODELS["claude"]
    openai_model: str = DEFAULT_PROVIDER_MODELS["openai"]
    openrouter_model: str = DEFAULT_PROVIDER_MODELS["openrouter"]
    groq_model: str = DEFAULT_PROVIDER_MODELS["groq"]
    mistral_model: str = DEFAULT_PROVIDER_MODELS["mistral"]
    deepseek_model: str = DEFAULT_PROVIDER_MODELS["deepseek"]
    temperature: float = 0.4
    ollama_num_ctx: int = 16384
    ollama_reasoning: bool = False
    wake_word: str = "jarvis"
    wake_words: list[str] = field(default_factory=lambda: ["jarvis", "hey jarvis", "ok jarvis", "dis jarvis"])
    wake_word_enabled: bool = False
    active_window_seconds: float = 30.0
    whisper_model: str = "medium"
    whisper_device: str = "cpu"
    enable_hud: bool = True
    enable_watchdog: bool = True
    text_only: bool = False
    db_path: Path = field(default_factory=lambda: Path.home() / ".jarvis" / "jarvis.db")
    notes_path: Path = field(default_factory=lambda: Path.home() / ".jarvis" / "notes.json")
    max_history_messages: int = 30

    def active_model(self) -> str:
        """Return the model identifier corresponding to :attr:`provider`.

        :return: Active model name.
        :rtype: str
        :raises ValueError: If :attr:`provider` is not in :data:`VALID_PROVIDERS`.

        **Usage example**::

            cfg = JarvisConfig(provider="gemini")
            assert cfg.active_model() == "gemini-2.5-flash"
        """
        norm = normalize_provider(self.provider)
        attr_name = f"{norm}_model"
        if norm in VALID_PROVIDERS and hasattr(self, attr_name):
            return str(getattr(self, attr_name))
        raise ValueError(f"Invalid provider {self.provider!r}; expected one of {VALID_PROVIDERS}")

    def _set_model_for_provider(self, provider: str, model_name: str) -> None:
        """Assign ``model_name`` to the field matching ``provider``.

        :param provider: Canonical provider identifier.
        :type provider: str
        :param model_name: Non-empty model name.
        :type model_name: str

        **Usage example**::

            cfg = JarvisConfig()
            cfg._set_model_for_provider("claude", "claude-sonnet-4-5")
        """
        attr_name = f"{normalize_provider(provider)}_model"
        if hasattr(self, attr_name):
            setattr(self, attr_name, model_name)

    def validate(self) -> None:
        """Validate all configuration fields and raise on invalid state.

        :return: None.
        :rtype: None
        :raises ValueError: If any configuration value is out of range or empty.

        **Usage example**::

            cfg = JarvisConfig()
            cfg.validate()
        """
        if self.provider not in VALID_PROVIDERS:
            raise ValueError(f"Invalid provider {self.provider!r}; expected one of {VALID_PROVIDERS}")
        if not self.active_model().strip():
            raise ValueError(f"Active model for provider {self.provider!r} must be non-empty")
        if isinstance(self.temperature, bool) or not math.isfinite(self.temperature):
            raise ValueError(f"temperature must be a finite float, got {self.temperature!r}")
        if not 0.0 <= self.temperature <= 2.0:
            raise ValueError(f"temperature must be between 0.0 and 2.0, got {self.temperature}")
        if isinstance(self.ollama_num_ctx, bool) or self.ollama_num_ctx < 512:
            raise ValueError(f"ollama_num_ctx must be >= 512, got {self.ollama_num_ctx!r}")
        if not self.wake_word.strip():
            raise ValueError("wake_word must be non-empty")
        if not self.wake_words or any(not w.strip() for w in self.wake_words):
            raise ValueError("wake_words must contain at least one non-empty phrase")
        if isinstance(self.active_window_seconds, bool) or not math.isfinite(self.active_window_seconds):
            raise ValueError(f"active_window_seconds must be finite, got {self.active_window_seconds!r}")
        if self.active_window_seconds <= 0.0:
            raise ValueError(f"active_window_seconds must be > 0, got {self.active_window_seconds}")
        if not self.whisper_model.strip():
            raise ValueError("whisper_model must be non-empty")
        if not self.whisper_device.strip():
            raise ValueError("whisper_device must be non-empty")
        if isinstance(self.max_history_messages, bool) or self.max_history_messages < 1:
            raise ValueError(f"max_history_messages must be >= 1, got {self.max_history_messages!r}")

    @classmethod
    def from_env_and_args(
        cls,
        argv: Sequence[str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> JarvisConfig:
        """Build and validate a configuration from environment variables and CLI args.

        Precedence order is CLI flags > ``JARVIS_*`` environment variables > defaults.

        :param argv: Optional CLI argument list; defaults to ``sys.argv[1:]`` when ``None``.
        :type argv: Sequence[str] | None
        :param env: Optional environment mapping; defaults to :data:`os.environ`.
        :type env: Mapping[str, str] | None
        :return: Validated configuration instance.
        :rtype: JarvisConfig
        :raises ValueError: If any environment variable or resolved setting is invalid.

        **Usage example**::

            cfg = JarvisConfig.from_env_and_args(["--text-only"], env={"JARVIS_PROVIDER": "ollama"})
            assert cfg.text_only is True
        """
        if env is None:
            _load_default_env_files()
            source: Mapping[str, str] = os.environ
        else:
            source = env
        cfg = cls()

        if raw := source.get("JARVIS_PROVIDER"):
            norm_prov = normalize_provider(raw)
            cfg.provider = detect_provider_from_env(source) if norm_prov == "auto" else norm_prov
        for prov_name in VALID_PROVIDERS:
            env_key = f"JARVIS_{prov_name.upper()}_MODEL"
            if raw := source.get(env_key):
                cfg._set_model_for_provider(prov_name, raw.strip())
        if raw := source.get("JARVIS_ANTHROPIC_MODEL"):
            cfg.claude_model = raw.strip()
        if raw := source.get("JARVIS_CHATGPT_MODEL"):
            cfg.openai_model = raw.strip()
        if raw := source.get("JARVIS_MODEL"):
            cfg._set_model_for_provider(cfg.provider, raw.strip())
        if raw := source.get("JARVIS_TEMPERATURE"):
            cfg.temperature = _parse_float(raw, "JARVIS_TEMPERATURE")
        if raw := source.get("JARVIS_OLLAMA_NUM_CTX"):
            cfg.ollama_num_ctx = _parse_int(raw, "JARVIS_OLLAMA_NUM_CTX")
        if raw := source.get("JARVIS_OLLAMA_REASONING"):
            cfg.ollama_reasoning = _parse_bool(raw, "JARVIS_OLLAMA_REASONING")
        if raw := source.get("JARVIS_WAKE_WORDS"):
            cfg.wake_words = [item.strip().lower() for item in raw.split(",") if item.strip()]
        if raw := source.get("JARVIS_WAKE_WORD"):
            cfg.wake_word = raw.strip().lower()
            if cfg.wake_word and cfg.wake_word not in cfg.wake_words:
                cfg.wake_words.insert(0, cfg.wake_word)
        if raw := source.get("JARVIS_WAKE_WORD_ENABLED"):
            cfg.wake_word_enabled = _parse_bool(raw, "JARVIS_WAKE_WORD_ENABLED")
        if raw := source.get("JARVIS_ACTIVE_WINDOW") or source.get("JARVIS_ACTIVE_WINDOW_SECONDS"):
            cfg.active_window_seconds = _parse_float(raw, "JARVIS_ACTIVE_WINDOW")
        if raw := source.get("JARVIS_WHISPER_MODEL"):
            cfg.whisper_model = raw.strip()
        if raw := source.get("JARVIS_WHISPER_DEVICE"):
            cfg.whisper_device = raw.strip()
        if raw := source.get("JARVIS_ENABLE_HUD"):
            cfg.enable_hud = _parse_bool(raw, "JARVIS_ENABLE_HUD")
        if raw := source.get("JARVIS_ENABLE_WATCHDOG"):
            cfg.enable_watchdog = _parse_bool(raw, "JARVIS_ENABLE_WATCHDOG")
        if raw := source.get("JARVIS_TEXT_ONLY"):
            cfg.text_only = _parse_bool(raw, "JARVIS_TEXT_ONLY")
        if raw := source.get("JARVIS_DB_PATH"):
            cfg.db_path = Path(raw.strip()).expanduser()
        if raw := source.get("JARVIS_NOTES_PATH"):
            cfg.notes_path = Path(raw.strip()).expanduser()
        if raw := source.get("JARVIS_MAX_HISTORY") or source.get("JARVIS_MAX_HISTORY_MESSAGES"):
            cfg.max_history_messages = _parse_int(raw, "JARVIS_MAX_HISTORY")

        args = _build_arg_parser().parse_args(None if argv is None else list(argv))

        if args.provider is not None:
            norm_cli = normalize_provider(args.provider)
            cfg.provider = detect_provider_from_env(source) if norm_cli == "auto" else norm_cli
        if args.model is not None:
            cfg._set_model_for_provider(cfg.provider, args.model.strip())
        if args.temperature is not None:
            cfg.temperature = args.temperature
        if args.wake_word is not None:
            cfg.wake_word = args.wake_word.strip().lower()
            if cfg.wake_word and cfg.wake_word not in cfg.wake_words:
                cfg.wake_words.insert(0, cfg.wake_word)
        if args.wake_word_enabled is not None:
            cfg.wake_word_enabled = args.wake_word_enabled
        if args.active_window is not None:
            cfg.active_window_seconds = args.active_window
        if args.whisper_model is not None:
            cfg.whisper_model = args.whisper_model.strip()
        if args.whisper_device is not None:
            cfg.whisper_device = args.whisper_device.strip()
        if args.no_hud:
            cfg.enable_hud = False
        if args.no_watchdog:
            cfg.enable_watchdog = False
        if args.text_only:
            cfg.text_only = True
        if args.db_path is not None:
            cfg.db_path = Path(args.db_path).expanduser()
        if args.notes_path is not None:
            cfg.notes_path = Path(args.notes_path).expanduser()
        if args.max_history is not None:
            cfg.max_history_messages = args.max_history
        if args.reasoning:
            cfg.ollama_reasoning = True

        cfg.validate()
        return cfg
