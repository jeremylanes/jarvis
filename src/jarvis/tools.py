"""Unified 13-tool Stark OS toolkit for J.A.R.V.I.S.

Provides pure-Python helpers, explicit security guards, and a single factory
:func:`create_jarvis_tools` returning 13 focused LangChain ``@tool`` objects
with zero duplicate wrapper layers.

**Usage example**::

    from unittest.mock import MagicMock
    from jarvis.tools import create_jarvis_tools

    tools = create_jarvis_tools(MagicMock(), MagicMock(), MagicMock())
    assert len(tools) == 13
"""

import ast
import base64
import html
import json
import logging
import math
import operator
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, quote, unquote, urlparse

import psutil
import requests
from langchain_core.tools import tool

logger = logging.getLogger(__name__)

_HTTP_USER_AGENT: str = "JARVIS-StarkOS/1.0 (+https://localhost; local-assistant)"
_MAX_MATH_EXPR_LEN: int = 512
_MAX_MATH_EXPONENT: int = 1000
_MAX_FACTORIAL_N: int = 170
_MAX_SHELL_OUTPUT_CHARS: int = 4000
_MAX_FILE_READ_CHARS: int = 12000
_MAX_SEARCH_SECONDS: float = 5.0
_SKIP_SEARCH_DIRS: frozenset[str] = frozenset(
    {"node_modules", "__pycache__", "venv", ".venv", "dist", "build", "target", "site-packages"}
)
_PLAYERCTL_ALLOWED: frozenset[str] = frozenset(
    {"play", "pause", "play-pause", "next", "previous", "stop", "status"}
)
_NEWS_KEYWORDS: frozenset[str] = frozenset(
    {
        "actu",
        "actualite",
        "actualites",
        "news",
        "info",
        "infos",
        "journal",
        "direct",
        "breaking",
        "crise",
        "guerre",
        "election",
        "elections",
        "politique",
        "economie",
        "bourse",
        "aujourd",
        "hier",
        "derniere",
        "dernieres",
        "score",
        "match",
    }
)
_WORLD_NEWS_DEFAULT_QUERY: str = (
    "RDC Congo Kinshasa Burundi Etats-Unis Chine Europe Occident economie politique"
)
_TECH_NEWS_DEFAULT_QUERY: str = (
    "Linux Docker Python Django Tailwind Alpine.js Traefik django-coton"
)
_SHORTHAND_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bkin\b", re.IGNORECASE), "Kinshasa"),
    (re.compile(r"\brdc\b", re.IGNORECASE), "RDC Congo Kinshasa"),
    (re.compile(r"\bbuja\b", re.IGNORECASE), "Bujumbura Burundi"),
)
_DANGEROUS_SHELL_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(
            r"\brm\b(?=[^\n;|&]*(?:-[a-zA-Z]*r|--recursive))(?=[^\n;|&]*(?:-[a-zA-Z]*f|--force))"
            r"[^\n;|&]*\s(?:/\*?(?:\s|$|;|&|\|)|~(?:/|\s|$)|\$HOME(?:/|\s|$))",
            re.IGNORECASE,
        ),
        "Recursive forced deletion of root or home directory is forbidden.",
    ),
    (
        re.compile(r"\bmkfs(?:\.[a-z0-9_+-]+)?\b", re.IGNORECASE),
        "Filesystem formatting commands (mkfs) are forbidden.",
    ),
    (
        re.compile(r"\bdd\b[^\n;|&]*\bof=/dev/(?:sd|hd|vd|nvme|mmcblk|disk)", re.IGNORECASE),
        "Raw block device writes with dd are forbidden.",
    ),
    (
        re.compile(r">\s*/dev/(?:sd|hd|vd|nvme|mmcblk|disk)", re.IGNORECASE),
        "Direct redirection to raw block devices is forbidden.",
    ),
    (
        re.compile(r":\s*\(\s*\)\s*\{[^}]*:\s*\|\s*:[^}]*&\s*\}|(\w+)\s*\(\s*\)\s*\{[^}]*\|\s*\1\s*&"),
        "Fork bomb pattern detected and blocked.",
    ),
    (
        re.compile(
            r"(?:^|[^A-Za-z0-9_-])(?:\.env(?:[.*?\w-]*)|[\w.-]+\.env(?:[*?]?))(?:$|[^A-Za-z0-9_-])",
            re.IGNORECASE,
        ),
        "Access to .env files is forbidden for security.",
    ),
    (
        re.compile(r"(?:^|[^A-Za-z0-9_-])\.ssh(?:/|[*?]|$|[^A-Za-z0-9_-])", re.IGNORECASE),
        "Access to ~/.ssh directory is forbidden for security.",
    ),
)
_MATH_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_MATH_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}
_MATH_FUNCTIONS: dict[str, Any] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "atan2": math.atan2,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "pow": pow,
    "floor": math.floor,
    "ceil": math.ceil,
    "degrees": math.degrees,
    "radians": math.radians,
    "hypot": math.hypot,
    "gcd": math.gcd,
    "factorial": math.factorial,
}
_VISION_MODEL_HINTS: tuple[str, ...] = (
    "-vl",
    "vl:",
    "vision",
    "llava",
    "minicpm-v",
    "bakllava",
    "moondream",
)

_NOTES_PATH: Path = Path.home() / ".jarvis_notes.json"


def normalize_text(text: str) -> str:
    """Normalize text by stripping accents, lowercasing, and collapsing whitespace.

    :param text: Input text string.
    :type text: str
    :return: ASCII-folded lowercase string with single-space separators.
    :rtype: str

    **Usage example**::

        assert normalize_text("  Été  à Kinshasa ") == "ete a kinshasa"
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_only = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"\s+", " ", ascii_only).strip().lower()


def normalize_search_query(query: str) -> str:
    """Clean a search query and expand common French geographical shorthand.

    Expands standalone tokens ``kin`` to ``Kinshasa``, ``rdc`` to
    ``RDC Congo Kinshasa``, and ``buja`` to ``Bujumbura Burundi``.

    :param query: Raw search query string.
    :type query: str
    :return: Cleaned query with expanded shorthand terms.
    :rtype: str

    **Usage example**::

        assert normalize_search_query("actu kin") == "actu Kinshasa"
    """
    cleaned = re.sub(r"\s+", " ", (query or "").strip())
    if not cleaned:
        return ""
    expanded = cleaned
    for pattern, replacement in _SHORTHAND_EXPANSIONS:
        expanded = pattern.sub(replacement, expanded)
    return re.sub(r"\s+", " ", expanded).strip()


def _eval_math_node(node: ast.AST) -> float | int:
    """Recursively evaluate a single validated AST node for :func:`safe_eval_math`.

    :param node: AST node parsed from a mathematical expression.
    :type node: ast.AST
    :return: Computed numeric result.
    :rtype: float | int
    :raises ValueError: If the node is unsafe, unsupported, or out of bounds.

    **Usage example**::

        tree = ast.parse("2 + 2", mode="eval")
        assert _eval_math_node(tree.body) == 4
    """
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant in math expression: {node.value!r}")
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("Non-finite numeric constant is not allowed.")
        return node.value

    if isinstance(node, ast.Name):
        key = node.id.lower()
        if key in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[key]
        raise ValueError(f"Unknown identifier in math expression: {node.id!r}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _MATH_UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_math_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_fn = _MATH_BIN_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        left = _eval_math_node(node.left)
        right = _eval_math_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_MATH_EXPONENT:
            raise ValueError(f"Exponent {right} exceeds safe limit of {_MAX_MATH_EXPONENT}.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero.")
        try:
            result = op_fn(left, right)
        except (OverflowError, ZeroDivisionError, ValueError) as err:
            raise ValueError(f"Math evaluation failed: {err}") from err
        if isinstance(result, complex) or (isinstance(result, float) and not math.isfinite(result)):
            raise ValueError("Result is not a finite real number.")
        return result

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.keywords:
            raise ValueError("Only direct calls to allowed math functions without keywords are permitted.")
        func_name = node.func.id.lower()
        func = _MATH_FUNCTIONS.get(func_name)
        if func is None:
            raise ValueError(f"Unsupported math function: {node.func.id!r}")
        args = [_eval_math_node(arg) for arg in node.args]
        if func_name == "factorial":
            if len(args) != 1 or isinstance(args[0], bool) or not isinstance(args[0], int):
                raise ValueError("factorial() requires a single integer argument.")
            if args[0] < 0 or args[0] > _MAX_FACTORIAL_N:
                raise ValueError(f"factorial() argument must be in 0..{_MAX_FACTORIAL_N}.")
        if func_name == "pow" and len(args) >= 2 and abs(args[1]) > _MAX_MATH_EXPONENT:
            raise ValueError(f"Exponent {args[1]} exceeds safe limit of {_MAX_MATH_EXPONENT}.")
        try:
            result = func(*args)
        except (TypeError, ValueError, OverflowError) as err:
            raise ValueError(f"Function '{func_name}' failed: {err}") from err
        if isinstance(result, bool) or not isinstance(result, (int, float)):
            raise ValueError(f"Function '{func_name}' returned a non-numeric value.")
        if isinstance(result, float) and not math.isfinite(result):
            raise ValueError("Result is not a finite real number.")
        return result

    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def safe_eval_math(expression: str) -> float | int:
    """Safely evaluate a mathematical expression using a restricted AST walker.

    Never uses ``eval()``. Rejects expressions longer than 512 characters,
    booleans, unsafe AST nodes, exponents with ``abs(exp) > 1000``, and
    ``factorial`` arguments outside ``0..170``.

    :param expression: Mathematical expression string.
    :type expression: str
    :return: Computed integer or floating-point result.
    :rtype: float | int
    :raises ValueError: If the expression is invalid, unsafe, or out of bounds.

    **Usage example**::

        assert safe_eval_math("sqrt(144) + 2 ** 3") == 20.0
    """
    if not isinstance(expression, str):
        raise ValueError("Expression must be a string.")
    cleaned = expression.strip()
    if not cleaned:
        raise ValueError("Expression cannot be empty.")
    if len(cleaned) > _MAX_MATH_EXPR_LEN:
        raise ValueError(f"Expression exceeds maximum length of {_MAX_MATH_EXPR_LEN} characters.")
    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as err:
        raise ValueError(f"Invalid mathematical syntax: {err.msg}") from err
    return _eval_math_node(parsed.body)


def is_dangerous_shell_command(command: str) -> tuple[bool, str]:
    """Check whether a shell command violates the Stark OS safety blocklist.

    Blocks destructive root deletion, filesystem formatting, raw disk writes,
    fork bombs, ``.env`` file access, and ``~/.ssh`` directory access.

    :param command: Shell command string to inspect.
    :type command: str
    :return: Tuple ``(is_blocked, reason)``.
    :rtype: tuple[bool, str]

    **Usage example**::

        blocked, reason = is_dangerous_shell_command("rm -rf /")
        assert blocked is True
    """
    text = (command or "").strip()
    if not text:
        return False, ""
    for pattern, reason in _DANGEROUS_SHELL_RULES:
        if pattern.search(text):
            return True, reason
    return False, ""


def is_forbidden_path(path: Path) -> bool:
    """Determine whether a filesystem path targets ``.env`` files or ``~/.ssh``.

    Checks both the literal expanded path and the symlink-resolved path so
    symlinks pointing to restricted targets are always rejected.

    :param path: Filesystem path to validate.
    :type path: Path
    :return: ``True`` if access must be denied, ``False`` otherwise.
    :rtype: bool

    **Usage example**::

        from pathlib import Path
        assert is_forbidden_path(Path("~/.ssh/id_rsa")) is True
    """
    raw = path if isinstance(path, Path) else Path(str(path))
    expanded = raw.expanduser()
    candidates: list[Path] = [raw, expanded]
    try:
        candidates.append(expanded.resolve(strict=False))
    except OSError:
        pass

    ssh_home = Path.home() / ".ssh"
    for candidate in candidates:
        if candidate == ssh_home or ssh_home in candidate.parents:
            return True
        for part in candidate.parts:
            low = part.lower()
            if low == ".ssh" or low == ".env" or low.startswith(".env.") or low.endswith(".env"):
                return True
    return False


def capture_screen(output_path: Path | str | None = None) -> Path:
    """Capture the desktop screen into a PNG file using available Linux utilities.

    Tries tools in priority order: ``spectacle -b -n -o``, ``grim``,
    ``gnome-screenshot``, ``scrot``, and ImageMagick ``import``.

    :param output_path: Optional output PNG path; creates a temporary PNG when omitted.
    :type output_path: Path | str | None
    :return: Path to the captured screenshot PNG file.
    :rtype: Path
    :raises PermissionError: If ``output_path`` targets a forbidden location.
    :raises RuntimeError: If no screenshot utility succeeds.

    **Usage example**::

        shot = capture_screen("/tmp/screen.png")
    """
    created_temp = False
    if output_path is None or not str(output_path).strip():
        fd, tmp_name = tempfile.mkstemp(prefix="jarvis_screen_", suffix=".png")
        os.close(fd)
        target = Path(tmp_name)
        created_temp = True
    else:
        target = Path(output_path).expanduser()
        if is_forbidden_path(target):
            raise PermissionError(f"Refused forbidden screenshot path: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)

    commands: tuple[tuple[str, list[str]], ...] = (
        ("spectacle", ["spectacle", "-b", "-n", "-o", str(target)]),
        ("grim", ["grim", str(target)]),
        ("gnome-screenshot", ["gnome-screenshot", "-f", str(target)]),
        ("scrot", ["scrot", str(target)]),
        ("import", ["import", "-window", "root", str(target)]),
    )

    errors: list[str] = []
    for binary, cmd in commands:
        if not shutil.which(binary):
            continue
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
        except (OSError, subprocess.SubprocessError) as err:
            errors.append(f"{binary}: {err}")
            continue
        if proc.returncode == 0 and target.is_file() and target.stat().st_size > 0:
            return target
        err_msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        errors.append(f"{binary}: {err_msg}")

    if created_temp and target.exists():
        try:
            target.unlink()
        except OSError:
            pass

    if not errors:
        raise RuntimeError(
            "No supported screenshot utility found (install spectacle, grim, gnome-screenshot, scrot, or imagemagick)."
        )
    raise RuntimeError(f"All screenshot utilities failed: {'; '.join(errors)}")


def _select_vision_model(host: str, timeout: float) -> str:
    """Query Ollama ``/api/tags`` and select the best installed vision model.

    Prefers ``qwen3-vl:8b`` when installed, then any model matching vision hints.

    :param host: Base Ollama server URL without trailing slash.
    :type host: str
    :param timeout: HTTP timeout in seconds.
    :type timeout: float
    :return: Selected Ollama vision model tag.
    :rtype: str
    :raises RuntimeError: If Ollama is unreachable or no vision model is installed.

    **Usage example**::

        model = _select_vision_model("http://localhost:11434", 5.0)
    """
    try:
        resp = requests.get(f"{host}/api/tags", timeout=min(timeout, 5.0))
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as err:
        raise RuntimeError(f"Could not query Ollama models at {host}: {err}") from err

    models = [
        item["name"].strip()
        for item in payload.get("models", [])
        if isinstance(item, dict) and isinstance(item.get("name"), str) and item["name"].strip()
    ]
    for name in models:
        if name.lower() == "qwen3-vl:8b" or name.lower().startswith("qwen3-vl"):
            return name
    for name in models:
        low = name.lower()
        if any(hint in low for hint in _VISION_MODEL_HINTS):
            return name
    raise RuntimeError(
        "No vision model installed in Ollama. Install one with: ollama pull qwen3-vl:8b"
    )


def analyze_image_with_ollama(
    image_path: Path | str,
    question: str,
    model: str | None = None,
    base_url: str | None = None,
    timeout: float = 45.0,
) -> str:
    """Analyze a local image using an Ollama multimodal vision model.

    Auto-detects ``qwen3-vl:8b`` or any installed vision model when ``model`` is
    omitted, encodes the image as base64, and posts to ``/api/chat`` with
    ``think=False``.

    :param image_path: Local path to the image file.
    :type image_path: Path | str
    :param question: Question or prompt describing what to inspect.
    :type question: str
    :param model: Optional explicit Ollama vision model tag.
    :type model: str | None
    :param base_url: Optional Ollama server URL; defaults to ``OLLAMA_HOST``.
    :type base_url: str | None
    :param timeout: HTTP request timeout in seconds.
    :type timeout: float
    :return: Vision model textual analysis.
    :rtype: str
    :raises PermissionError: If ``image_path`` targets a forbidden path.
    :raises FileNotFoundError: If ``image_path`` does not exist.
    :raises RuntimeError: If Ollama vision analysis fails.

    **Usage example**::

        summary = analyze_image_with_ollama("/tmp/screen.png", "Describe this window.")
    """
    img = Path(image_path).expanduser()
    if is_forbidden_path(img):
        raise PermissionError(f"Access refused for security: {img}")
    if not img.is_file():
        raise FileNotFoundError(f"Image file not found: {img}")

    raw_host = (base_url or os.environ.get("OLLAMA_HOST") or "http://localhost:11434").strip().rstrip("/")
    host = raw_host if raw_host.startswith(("http://", "https://")) else f"http://{raw_host}"
    selected_model = (model or "").strip() or _select_vision_model(host, timeout)
    encoded_image = base64.b64encode(img.read_bytes()).decode("ascii")
    prompt_text = (question or "").strip() or "Describe accurately what is shown in this image."

    try:
        resp = requests.post(
            f"{host}/api/chat",
            json={
                "model": selected_model,
                "stream": False,
                "think": False,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt_text,
                        "images": [encoded_image],
                    }
                ],
            },
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
    except (requests.RequestException, ValueError) as err:
        raise RuntimeError(f"Ollama vision request failed ({selected_model}): {err}") from err

    content = str((data.get("message") or {}).get("content") or "").strip()
    if not content:
        raise RuntimeError(f"Ollama vision model '{selected_model}' returned an empty response.")
    return content


def fetch_rss_news(query: str, limit: int = 5) -> list[dict[str, str]]:
    """Fetch live French news headlines from Google News RSS.

    :param query: Search query string (normalized via :func:`normalize_search_query`).
    :type query: str
    :param limit: Maximum number of news entries to return (clamped to ``1..20``).
    :type limit: int
    :return: List of dictionaries containing ``title``, ``link``, ``published``, and ``source``.
    :rtype: list[dict[str, str]]
    :raises RuntimeError: If the HTTP request or RSS XML parsing fails.

    **Usage example**::

        headlines = fetch_rss_news("rdc", limit=3)
    """
    capped = max(1, min(int(limit), 20))
    normalized = normalize_search_query(query)
    if normalized:
        url = "https://news.google.com/rss/search"
        params = {"q": normalized, "hl": "fr", "gl": "FR", "ceid": "FR:fr"}
    else:
        url = "https://news.google.com/rss"
        params = {"hl": "fr", "gl": "FR", "ceid": "FR:fr"}

    try:
        resp = requests.get(
            url,
            params=params,
            headers={"User-Agent": _HTTP_USER_AGENT},
            timeout=10,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except (requests.RequestException, ET.ParseError) as err:
        raise RuntimeError(f"Failed to fetch Google News RSS: {err}") from err

    results: list[dict[str, str]] = []
    for item in root.findall(".//item"):
        title = html.unescape((item.findtext("title") or "").strip())
        link = (item.findtext("link") or "").strip()
        published = (item.findtext("pubDate") or "").strip()
        source = html.unescape((item.findtext("source") or "").strip())
        if not title:
            continue
        results.append(
            {
                "title": re.sub(r"\s+", " ", title),
                "link": link,
                "published": published,
                "source": source,
            }
        )
        if len(results) >= capped:
            break
    return results


def set_notes_path(path: Path | str) -> Path:
    """Configure the default JSON storage file path for quick notes.

    :param path: Target filesystem path for notes storage.
    :type path: Path | str
    :return: Expanded target path.
    :rtype: Path
    :raises PermissionError: If ``path`` targets a forbidden location.

    **Usage example**::

        notes_file = set_notes_path("/tmp/jarvis_notes.json")
    """
    global _NOTES_PATH
    resolved = Path(path).expanduser()
    if is_forbidden_path(resolved):
        raise PermissionError(f"Refused forbidden notes path: {resolved}")
    _NOTES_PATH = resolved
    return _NOTES_PATH


def _strip_html_tags(raw_html: str) -> str:
    """Remove HTML tags, scripts, styles, and collapse entities into clean text.

    :param raw_html: Raw HTML markup string.
    :type raw_html: str
    :return: Readable plain text.
    :rtype: str

    **Usage example**::

        assert _strip_html_tags("<p>Hello &amp; <b>world</b></p>") == "Hello & world"
    """
    cleaned = re.sub(
        r"<(script|style|noscript|svg|head)\b[^>]*>.*?</\1>",
        " ",
        raw_html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = html.unescape(cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def _extract_ddg_url(href: str) -> str:
    """Decode DuckDuckGo redirect links into their real destination URL.

    :param href: Raw ``href`` attribute from a DuckDuckGo HTML result link.
    :type href: str
    :return: Clean destination URL string.
    :rtype: str

    **Usage example**::

        url = _extract_ddg_url("//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com")
        assert url == "https://example.com"
    """
    unescaped = html.unescape(href.strip())
    if unescaped.startswith("//"):
        unescaped = f"https:{unescaped}"
    parsed = urlparse(unescaped)
    query_params = parse_qs(parsed.query)
    if "uddg" in query_params and query_params["uddg"]:
        return unquote(query_params["uddg"][0])
    return unescaped


def _is_news_query(query: str) -> bool:
    """Return ``True`` when a search query asks for current events or news.

    :param query: Raw search query string.
    :type query: str
    :return: ``True`` if any news keyword is present.
    :rtype: bool

    **Usage example**::

        assert _is_news_query("actualite Kinshasa") is True
    """
    tokens = set(re.findall(r"[a-z0-9]+", normalize_text(query)))
    return bool(tokens & _NEWS_KEYWORDS)


def _load_notes(notes_file: Path) -> list[dict[str, str]]:
    """Load saved note entries from a JSON file.

    :param notes_file: Path to the JSON notes file.
    :type notes_file: Path
    :return: List of note entry dictionaries.
    :rtype: list[dict[str, str]]
    :raises RuntimeError: If an existing notes file cannot be read or parsed.

    **Usage example**::

        notes = _load_notes(Path("/tmp/nonexistent_notes.json"))
    """
    if not notes_file.exists():
        return []
    try:
        data = json.loads(notes_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as err:
        raise RuntimeError(f"Failed to read notes file '{notes_file}': {err}") from err
    if not isinstance(data, list):
        raise RuntimeError(f"Invalid notes format in '{notes_file}': expected JSON list.")
    return [entry for entry in data if isinstance(entry, dict)]


def _save_notes(notes_file: Path, notes: list[dict[str, str]]) -> None:
    """Persist note entries to a JSON file, creating parent directories if needed.

    :param notes_file: Path to the JSON notes file.
    :type notes_file: Path
    :param notes: Note entries to write.
    :type notes: list[dict[str, str]]
    :return: None
    :rtype: None
    :raises OSError: If writing the file fails.

    **Usage example**::

        _save_notes(Path("/tmp/jarvis_notes.json"), [])
    """
    notes_file.parent.mkdir(parents=True, exist_ok=True)
    notes_file.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")


def _format_memory_facts(facts: Any) -> str:
    """Format memory facts returned by ``memory_store`` as clean plain-text lines.

    :param facts: Sequence of ``MemoryFact`` objects, dicts, or strings.
    :type facts: Any
    :return: Formatted human-readable fact list.
    :rtype: str

    **Usage example**::

        text = _format_memory_facts([{"category": "user", "key": "city", "value": "Kinshasa"}])
    """
    if not facts:
        return "No matching personal memories found."
    if isinstance(facts, str):
        return facts
    lines: list[str] = []
    for fact in facts:
        if isinstance(fact, dict):
            cat = fact.get("category", "general")
            key = fact.get("key", "")
            val = fact.get("value", "")
            lines.append(f"[{cat}] {key}: {val}")
        elif hasattr(fact, "category") and hasattr(fact, "key") and hasattr(fact, "value"):
            lines.append(f"[{fact.category}] {fact.key}: {fact.value}")
        else:
            lines.append(str(fact))
    return "\n".join(lines)


def _format_scheduled_items(items: Any) -> str:
    """Format ``ScheduledItem`` objects with human-readable local datetimes.

    :param items: Sequence of ``ScheduledItem`` objects, dicts, or strings.
    :type items: Any
    :return: Formatted human-readable schedule list.
    :rtype: str

    **Usage example**::

        text = _format_scheduled_items([])
        assert "No active" in text
    """
    if not items:
        return "No active timers or reminders."
    if isinstance(items, str):
        return items
    lines: list[str] = []
    for item in items:
        if hasattr(item, "trigger_at") and hasattr(item, "id"):
            when_str = datetime.fromtimestamp(float(item.trigger_at)).strftime("%Y-%m-%d %H:%M:%S")
            lines.append(
                f"#{item.id} [{item.kind}] {item.title}: {item.message} at {when_str} ({item.status})"
            )
        elif isinstance(item, dict):
            raw_ts = item.get("trigger_at")
            when_str = (
                datetime.fromtimestamp(float(raw_ts)).strftime("%Y-%m-%d %H:%M:%S")
                if isinstance(raw_ts, (int, float))
                else str(raw_ts or "")
            )
            lines.append(
                f"#{item.get('id', '?')} [{item.get('kind', 'item')}] "
                f"{item.get('title', '')}: {item.get('message', '')} at {when_str}"
            )
        else:
            lines.append(str(item))
    return "\n".join(lines)


def _parse_int_arg(raw: str) -> int | None:
    """Parse an optional signed integer string, returning ``None`` if invalid.

    :param raw: Candidate numeric string.
    :type raw: str
    :return: Parsed integer or ``None``.
    :rtype: int | None

    **Usage example**::

        assert _parse_int_arg("42") == 42
        assert _parse_int_arg("abc") is None
    """
    cleaned = raw.strip().rstrip("%")
    if not cleaned:
        return None
    try:
        return int(cleaned)
    except ValueError:
        return None


def _run_subprocess_safe(
    cmd: list[str],
    *,
    input_text: str | None = None,
    timeout: float = 5.0,
) -> tuple[subprocess.CompletedProcess[str] | None, str]:
    """Run a desktop utility command safely without raising subprocess exceptions.

    :param cmd: Argument vector to execute.
    :type cmd: list[str]
    :param input_text: Optional standard input payload.
    :type input_text: str | None
    :param timeout: Timeout in seconds.
    :type timeout: float
    :return: Pair ``(completed_process, error_message)``.
    :rtype: tuple[subprocess.CompletedProcess[str] | None, str]

    **Usage example**::

        proc, err = _run_subprocess_safe(["echo", "ok"])
    """
    try:
        proc = subprocess.run(
            cmd,
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc, ""
    except subprocess.TimeoutExpired:
        return None, f"Command '{cmd[0]}' timed out after {timeout:g}s."
    except (OSError, subprocess.SubprocessError) as err:
        return None, f"Command '{cmd[0]}' failed: {err}"


_DEFAULT_SEARXNG_URL: str = "http://127.0.0.1:8888"
_LOCAL_BROWSERS: tuple[str, ...] = ("google-chrome", "chromium", "chromium-browser", "brave-browser")
_JS_SHELL_HINTS: tuple[str, ...] = (
    "enable javascript",
    "javascript is required",
    "turn on javascript",
    "activer javascript",
    "please enable cookies",
)


def _search_searxng(query: str, max_results: int) -> list[str]:
    """Query local self-hosted SearXNG JSON API (defaults to ``http://127.0.0.1:8888``).

    Zero API keys or external dependencies required. Set ``SEARXNG_URL=off`` to
    explicitly disable local SearXNG probing.

    :param query: Normalized search query string.
    :type query: str
    :param max_results: Maximum number of formatted results to return.
    :type max_results: int
    :return: Formatted result lines, or an empty list if unavailable.
    :rtype: list[str]

    **Usage example**::

        lines = _search_searxng("vol kinshasa kigali", max_results=5)
    """
    raw_base = os.environ.get("SEARXNG_URL", _DEFAULT_SEARXNG_URL).strip().rstrip("/")
    if not raw_base or raw_base.lower() in {"off", "none", "false", "0"}:
        return []
    base = raw_base if raw_base.startswith(("http://", "https://")) else f"http://{raw_base}"
    try:
        resp = requests.get(
            f"{base}/search",
            params={"q": query, "format": "json", "language": "fr"},
            headers={"User-Agent": _HTTP_USER_AGENT},
            timeout=(1.5, 10.0),
        )
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as err:
        logger.debug("Local SearXNG unavailable for '%s': %s", query, err)
        return []

    lines: list[str] = []
    for idx, item in enumerate(payload.get("results", [])[:max_results], 1):
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        snippet = str(item.get("content") or "").strip()
        if not title and not snippet:
            continue
        entry = f"{idx}. {title}" + (f" ({url})" if url else "")
        if snippet:
            entry += f"\n   {snippet}"
        lines.append(entry)
    return lines


def _fetch_dom_with_local_browser(url: str, timeout: float = 15.0) -> str:
    """Render a JavaScript-heavy webpage using an already-installed local Chromium browser.

    Uses ``--headless=new --dump-dom`` with zero Python browser dependencies.

    :param url: Target ``http://`` or ``https://`` URL.
    :type url: str
    :param timeout: Maximum seconds to wait for DOM dump.
    :type timeout: float
    :return: Rendered HTML string, or empty string if no compatible browser is available.
    :rtype: str

    **Usage example**::

        dom = _fetch_dom_with_local_browser("https://example.com")
    """
    browser_bin = ""
    for candidate in _LOCAL_BROWSERS:
        found = shutil.which(candidate)
        if found:
            browser_bin = found
            break
    if not browser_bin:
        return ""

    cmd = [
        browser_bin,
        "--headless=new",
        "--disable-gpu",
        "--no-first-run",
        "--disable-extensions",
        "--virtual-time-budget=5000",
        "--dump-dom",
        url,
    ]
    proc, err = _run_subprocess_safe(cmd, timeout=timeout)
    if err or proc is None or proc.returncode != 0:
        logger.debug("Local headless browser dump failed for '%s': %s", url, err)
        return ""
    return proc.stdout or ""


def _needs_js_rendering(body_text: str) -> bool:
    """Detect whether static HTTP text looks like an unrendered JavaScript SPA shell.

    :param body_text: Stripped text extracted from a static HTTP response.
    :type body_text: str
    :return: ``True`` if headless browser rendering is likely required.
    :rtype: bool

    **Usage example**::

        assert _needs_js_rendering("Please enable JavaScript.") is True
    """
    low = body_text.lower()
    return len(body_text.strip()) < 220 or any(hint in low for hint in _JS_SHELL_HINTS)


def _search_ddg_instant_answer(query: str, max_results: int) -> list[str]:
    """Query the official public DuckDuckGo Instant Answer JSON API.

    :param query: Normalized search query string.
    :type query: str
    :param max_results: Maximum related topics to include.
    :type max_results: int
    :return: Formatted lines from instant answers, or an empty list.
    :rtype: list[str]

    **Usage example**::

        lines = _search_ddg_instant_answer("Kinshasa", max_results=3)
    """
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": "1", "skip_disambig": "1"},
            headers={"User-Agent": _HTTP_USER_AGENT},
            timeout=8,
        )
        resp.raise_for_status()
        payload = resp.json()
    except (requests.RequestException, ValueError) as err:
        logger.debug("DuckDuckGo instant answer API failed: %s", err)
        return []

    lines: list[str] = []
    abstract = str(payload.get("AbstractText") or "").strip()
    abstract_url = str(payload.get("AbstractURL") or "").strip()
    if abstract:
        lines.append(f"Summary: {abstract}" + (f" ({abstract_url})" if abstract_url else ""))
    for topic in payload.get("RelatedTopics", []):
        if len(lines) >= max_results:
            break
        if isinstance(topic, dict) and topic.get("Text"):
            url = str(topic.get("FirstURL") or "").strip()
            lines.append(f"- {topic['Text']}" + (f" ({url})" if url else ""))
    return lines


def _run_volume_control(target: str, value: str) -> str:
    """Adjust or inspect system audio volume via ``pactl`` with ``amixer`` fallback.

    Clamps explicit volume percentages to ``0..150``.

    :param target: Sub-action (``get``, ``set``, ``up``, ``down``, ``mute``, ``unmute``,
        ``toggle``) or numeric percentage.
    :type target: str
    :param value: Optional numeric percentage or step size.
    :type value: str
    :return: Status message or explicit error string.
    :rtype: str

    **Usage example**::

        status = _run_volume_control("set", "50")
    """
    has_pactl = bool(shutil.which("pactl"))
    has_amixer = bool(shutil.which("amixer"))
    if not has_pactl and not has_amixer:
        return "Volume control unavailable: neither pactl nor amixer is installed."

    sub = target.strip().lower()
    direct_num = _parse_int_arg(target)
    val_num = _parse_int_arg(value)

    if direct_num is not None or sub in {"set", ""} and val_num is not None:
        raw_pct = direct_num if direct_num is not None else val_num
        assert raw_pct is not None
        clamped = max(0, min(150, raw_pct))
        cmd = (
            ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{clamped}%"]
            if has_pactl
            else ["amixer", "sset", "Master", f"{clamped}%"]
        )
        proc, err = _run_subprocess_safe(cmd, timeout=5.0)
        if err or proc is None:
            return f"Volume update failed: {err}"
        if proc.returncode != 0:
            return f"Volume update failed: {(proc.stderr or proc.stdout).strip()}"
        return f"Volume set to {clamped}%."

    if sub in {"mute", "unmute", "toggle"}:
        if has_pactl:
            pactl_arg = {"mute": "1", "unmute": "0", "toggle": "toggle"}[sub]
            cmd = ["pactl", "set-sink-mute", "@DEFAULT_SINK@", pactl_arg]
        else:
            cmd = ["amixer", "sset", "Master", sub]
        proc, err = _run_subprocess_safe(cmd, timeout=5.0)
        if err or proc is None:
            return f"Volume {sub} failed: {err}"
        if proc.returncode != 0:
            return f"Volume {sub} failed: {(proc.stderr or proc.stdout).strip()}"
        return f"Audio state updated: {sub}."

    if sub in {"up", "down"}:
        step = max(1, min(50, val_num if val_num is not None else 5))
        if has_pactl:
            delta = f"+{step}%" if sub == "up" else f"-{step}%"
            cmd = ["pactl", "set-sink-volume", "@DEFAULT_SINK@", delta]
        else:
            delta = f"{step}%+" if sub == "up" else f"{step}%-"
            cmd = ["amixer", "sset", "Master", delta]
        proc, err = _run_subprocess_safe(cmd, timeout=5.0)
        if err or proc is None:
            return f"Volume {sub} failed: {err}"
        if proc.returncode != 0:
            return f"Volume {sub} failed: {(proc.stderr or proc.stdout).strip()}"
        return f"Volume adjusted {sub} by {step}%."

    if sub in {"get", ""}:
        cmd = (
            ["pactl", "get-sink-volume", "@DEFAULT_SINK@"]
            if has_pactl
            else ["amixer", "sget", "Master"]
        )
        proc, err = _run_subprocess_safe(cmd, timeout=5.0)
        if err or proc is None:
            return f"Volume read failed: {err}"
        if proc.returncode != 0:
            return f"Volume read failed: {(proc.stderr or proc.stdout).strip()}"
        return proc.stdout.strip() or "Volume read returned empty output."

    return f"Invalid volume arguments: target='{target}', value='{value}'."


def _run_brightness_control(target: str, value: str) -> str:
    """Adjust or inspect screen brightness via ``brightnessctl``.

    Clamps explicit brightness percentages to ``5..100``.

    :param target: Sub-action (``get``, ``set``, ``up``, ``down``) or numeric percentage.
    :type target: str
    :param value: Optional numeric percentage or step size.
    :type value: str
    :return: Status message or explicit error string.
    :rtype: str

    **Usage example**::

        status = _run_brightness_control("set", "70")
    """
    if not shutil.which("brightnessctl"):
        return "Brightness control unavailable: brightnessctl is not installed."

    sub = target.strip().lower()
    direct_num = _parse_int_arg(target)
    val_num = _parse_int_arg(value)

    if direct_num is not None or sub in {"set", ""} and val_num is not None:
        raw_pct = direct_num if direct_num is not None else val_num
        assert raw_pct is not None
        clamped = max(5, min(100, raw_pct))
        proc, err = _run_subprocess_safe(["brightnessctl", "set", f"{clamped}%"], timeout=5.0)
        if err or proc is None:
            return f"Brightness update failed: {err}"
        if proc.returncode != 0:
            return f"Brightness update failed: {(proc.stderr or proc.stdout).strip()}"
        return f"Brightness set to {clamped}%."

    if sub in {"up", "down"}:
        step = max(1, min(50, val_num if val_num is not None else 10))
        arg = f"+{step}%" if sub == "up" else f"{step}%-"
        proc, err = _run_subprocess_safe(["brightnessctl", "set", arg], timeout=5.0)
        if err or proc is None:
            return f"Brightness {sub} failed: {err}"
        if proc.returncode != 0:
            return f"Brightness {sub} failed: {(proc.stderr or proc.stdout).strip()}"
        return f"Brightness adjusted {sub} by {step}%."

    if sub in {"get", ""}:
        proc, err = _run_subprocess_safe(["brightnessctl", "-m"], timeout=5.0)
        if err or proc is None:
            return f"Brightness read failed: {err}"
        if proc.returncode != 0:
            return f"Brightness read failed: {(proc.stderr or proc.stdout).strip()}"
        return proc.stdout.strip() or "Brightness read returned empty output."

    return f"Invalid brightness arguments: target='{target}', value='{value}'."


def _run_clipboard(action: str, text: str) -> str:
    """Read or write the system clipboard using Wayland or X11 utilities.

    Tries ``wl-paste``/``wl-copy``, then ``xclip``, then ``xsel``.

    :param action: Clipboard operation (``"read"`` or ``"write"``).
    :type action: str
    :param text: Text content for ``"write"``.
    :type text: str
    :return: Clipboard text, confirmation, or explicit error message.
    :rtype: str

    **Usage example**::

        msg = _run_clipboard("write", "hello")
    """
    if action == "read":
        if shutil.which("wl-paste"):
            cmd = ["wl-paste", "--no-newline"]
        elif shutil.which("xclip"):
            cmd = ["xclip", "-selection", "clipboard", "-o"]
        elif shutil.which("xsel"):
            cmd = ["xsel", "--clipboard", "--output"]
        else:
            return "No clipboard utility found (install wl-clipboard, xclip, or xsel)."
        proc, err = _run_subprocess_safe(cmd, timeout=5.0)
        if err or proc is None:
            return f"Clipboard read failed: {err}"
        if proc.returncode != 0:
            return f"Clipboard read failed: {(proc.stderr or 'command error').strip()}"
        return proc.stdout

    if not text:
        return "Clipboard text cannot be empty."
    if shutil.which("wl-copy"):
        cmd = ["wl-copy"]
    elif shutil.which("xclip"):
        cmd = ["xclip", "-selection", "clipboard", "-i"]
    elif shutil.which("xsel"):
        cmd = ["xsel", "--clipboard", "--input"]
    else:
        return "No clipboard utility found (install wl-clipboard, xclip, or xsel)."
    proc, err = _run_subprocess_safe(cmd, input_text=text, timeout=5.0)
    if err or proc is None:
        return f"Clipboard write failed: {err}"
    if proc.returncode != 0:
        return f"Clipboard write failed: {(proc.stderr or 'command error').strip()}"
    return f"Copied {len(text)} character(s) to clipboard."


@dataclass
class TurnBudget:
    """Thread-safe per-turn call limiter for web research tools.

    Prevents small local models from burning all reasoning steps in runaway
    ``web_search`` or ``fetch_webpage`` loops before executing requested actions.

    :param max_web_searches: Maximum ``web_search`` calls allowed per turn.
    :type max_web_searches: int
    :param max_webpage_fetches: Maximum ``fetch_webpage`` calls allowed per turn.
    :type max_webpage_fetches: int

    **Usage example**::

        budget = TurnBudget(max_web_searches=2, max_webpage_fetches=1)
        assert budget.consume_web_search() is True
        budget.reset()
    """

    max_web_searches: int = 2
    max_webpage_fetches: int = 1
    _web_searches: int = field(default=0, init=False)
    _webpage_fetches: int = field(default=0, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def reset(self) -> None:
        """Reset all per-turn counters at the beginning of a user turn.

        **Usage example**::

            budget = TurnBudget()
            budget.reset()
        """
        with self._lock:
            self._web_searches = 0
            self._webpage_fetches = 0

    def consume_web_search(self) -> bool:
        """Attempt to consume one ``web_search`` slot for the active turn.

        :return: ``True`` if allowed, ``False`` if the turn budget is exhausted.
        :rtype: bool

        **Usage example**::

            budget = TurnBudget(max_web_searches=1)
            assert budget.consume_web_search() is True
            assert budget.consume_web_search() is False
        """
        with self._lock:
            if self._web_searches >= self.max_web_searches:
                return False
            self._web_searches += 1
            return True

    def consume_webpage_fetch(self) -> bool:
        """Attempt to consume one ``fetch_webpage`` slot for the active turn.

        :return: ``True`` if allowed, ``False`` if the turn budget is exhausted.
        :rtype: bool

        **Usage example**::

            budget = TurnBudget(max_webpage_fetches=1)
            assert budget.consume_webpage_fetch() is True
            assert budget.consume_webpage_fetch() is False
        """
        with self._lock:
            if self._webpage_fetches >= self.max_webpage_fetches:
                return False
            self._webpage_fetches += 1
            return True


def create_jarvis_tools(
    memory_store: Any,
    scheduler: Any,
    model_manager: Any,
    notes_path: Path | None = None,
    turn_budget: TurnBudget | None = None,
) -> list[Any]:
    """Build the unified 13-tool Stark OS LangChain toolkit.

    :param memory_store: Persistent long-term memory backend.
    :type memory_store: Any
    :param scheduler: Persistent timer and reminder scheduler backend.
    :type scheduler: Any
    :param model_manager: Multi-provider transactional LLM manager.
    :type model_manager: Any
    :param notes_path: Optional custom JSON path for persistent notes.
    :type notes_path: pathlib.Path | None
    :param turn_budget: Optional per-turn web research limiter.
    :type turn_budget: TurnBudget | None
    :return: List of 13 LangChain ``BaseTool`` objects.
    :rtype: list[Any]
    :param notes_path: Optional explicit JSON notes file path override.
    :type notes_path: Path | None
    :return: List of exactly 13 LangChain ``@tool`` objects.
    :rtype: list[Any]
    :raises PermissionError: If ``notes_path`` targets a forbidden location.

    **Usage example**::

        from unittest.mock import MagicMock
        from jarvis.tools import create_jarvis_tools

        tools = create_jarvis_tools(MagicMock(), MagicMock(), MagicMock())
        assert len(tools) == 13
    """
    fixed_notes_path: Path | None = None
    if notes_path is not None:
        candidate = Path(notes_path).expanduser()
        if is_forbidden_path(candidate):
            raise PermissionError(f"Refused forbidden notes path: {candidate}")
        fixed_notes_path = candidate

    def _active_notes_path() -> Path:
        """Return the active notes storage path for this toolkit instance.

        :return: Resolved path to the notes JSON file.
        :rtype: Path

        **Usage example**::

            path = _active_notes_path()
        """
        return fixed_notes_path if fixed_notes_path is not None else _NOTES_PATH

    @tool
    def web_search(query: str, max_results: int = 5) -> str:
        """Search the live web using configured search APIs or public fallbacks.

        Checks configured official backends in priority order (``SEARXNG_URL``,
        ``TAVILY_API_KEY``, ``BRAVE_API_KEY``, ``GOOGLE_API_KEY`` Gemini grounding),
        then falls back to DuckDuckGo HTML/Instant Answer and Google News RSS.

        :param query: Search keywords or question.
        :type query: str
        :param max_results: Maximum number of results (clamped to ``1..10``).
        :type max_results: int
        :return: Formatted search results or explicit error message.
        :rtype: str

        **Usage example**::

            web_search.invoke({"query": "actualite kin", "max_results": 5})
        """
        normalized = normalize_search_query(query)
        if not normalized:
            return "Search query cannot be empty."
        if turn_budget is not None and not turn_budget.consume_web_search():
            return (
                "Research budget reached for this turn. Stop searching and IMMEDIATELY execute "
                "the requested action (such as writing project files with file_manager) using "
                "the information already gathered, then report what you created."
            )
        capped = max(1, min(int(max_results), 10))
        sections: list[str] = []
        web_lines: list[str] = []
        ddg_throttled = False

        # Tier 1: Local autonomous Docker SearXNG (zero API keys)
        web_lines = _search_searxng(normalized, capped)

        # Tier 2: Zero-config public fallbacks when local SearXNG is stopped
        if not web_lines:
            try:
                resp = requests.get(
                    "https://html.duckduckgo.com/html/",
                    params={"q": normalized, "kl": "fr-fr"},
                    headers={"User-Agent": _HTTP_USER_AGENT},
                    timeout=10,
                )
                if resp.status_code == 202:
                    ddg_throttled = True
                    logger.warning("DuckDuckGo HTML returned HTTP 202 throttle for '%s'", normalized)
                else:
                    resp.raise_for_status()
                    page = resp.text
                    link_matches = re.findall(
                        r"<a\b([^>]*class=\"[^\"]*result__a[^\"]*\"[^>]*)>(.*?)</a>",
                        page,
                        flags=re.IGNORECASE | re.DOTALL,
                    )
                    snippets = [
                        _strip_html_tags(raw)
                        for raw in re.findall(
                            r"<(?:a|div)\b[^>]*class=\"[^\"]*result__snippet[^\"]*\"[^>]*>(.*?)</(?:a|div)>",
                            page,
                            flags=re.IGNORECASE | re.DOTALL,
                        )
                    ]
                    for idx, (attrs, raw_title) in enumerate(link_matches[:capped]):
                        href_match = re.search(r'href="([^"]+)"', attrs, flags=re.IGNORECASE)
                        url = _extract_ddg_url(href_match.group(1)) if href_match else ""
                        title = _strip_html_tags(raw_title)
                        snippet = snippets[idx] if idx < len(snippets) else ""
                        entry = f"{idx + 1}. {title}"
                        if url:
                            entry += f" ({url})"
                        if snippet:
                            entry += f"\n   {snippet}"
                        web_lines.append(entry)
            except requests.RequestException as err:
                logger.warning("DuckDuckGo search failed for '%s': %s", normalized, err)
                sections.append(f"Web search request failed: {err}")

        if not web_lines:
            web_lines = _search_ddg_instant_answer(normalized, capped)

        if web_lines:
            sections.append("Web results:\n" + "\n".join(web_lines))

        if _is_news_query(query) or not web_lines:
            try:
                news_items = fetch_rss_news(normalized, limit=capped)
                if news_items:
                    news_lines = [
                        f"- {item['title']} ({item['source'] or 'News'}, {item['published']}) {item['link']}".strip()
                        for item in news_items
                    ]
                    sections.append("Live news:\n" + "\n".join(news_lines))
            except RuntimeError as err:
                logger.warning("News enrichment failed for '%s': %s", normalized, err)

        if ddg_throttled and not web_lines:
            sections.append(
                "Note: Local SearXNG is not running and DuckDuckGo throttled direct requests (HTTP 202). "
                "Start local SearXNG with './bin/up' for full zero-API-key live web search."
            )

        output = "\n\n".join(sections) if sections else f"No search results found for '{normalized}'."
        if len(output) > 2500:
            return f"{output[:2500]}\n...[truncated]"
        return output

    @tool
    def fetch_webpage(url: str, max_chars: int = 2200) -> str:
        """Fetch an HTTP or HTTPS webpage and extract clean readable text.

        Automatically falls back to an installed local headless Chromium browser
        (``--headless=new --dump-dom``) for JavaScript-rendered pages.

        :param url: Target ``http://`` or ``https://`` URL.
        :type url: str
        :param max_chars: Maximum returned characters (clamped to ``200..8000``).
        :type max_chars: int
        :return: Cleaned webpage text or explicit error message.
        :rtype: str

        **Usage example**::

            fetch_webpage.invoke({"url": "https://example.com", "max_chars": 2000})
        """
        raw_url = (url or "").strip()
        parsed = urlparse(raw_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            return f"Invalid URL '{url}': only http:// and https:// URLs are supported."
        if turn_budget is not None and not turn_budget.consume_webpage_fetch():
            return (
                "Webpage fetch budget reached for this turn. Stop fetching webpages and IMMEDIATELY "
                "execute the requested action (such as writing project files with file_manager) using "
                "the information already gathered, then report what you created."
            )
        capped = max(200, min(int(max_chars), 8000))
        html_text = ""
        try:
            resp = requests.get(raw_url, headers={"User-Agent": _HTTP_USER_AGENT}, timeout=12)
            resp.raise_for_status()
            html_text = resp.text
        except requests.RequestException as err:
            html_text = _fetch_dom_with_local_browser(raw_url)
            if not html_text:
                return f"Failed to fetch '{raw_url}': {err}"

        title_match = re.search(r"<title\b[^>]*>(.*?)</title>", html_text, flags=re.IGNORECASE | re.DOTALL)
        title = _strip_html_tags(title_match.group(1)) if title_match else ""
        body_text = _strip_html_tags(html_text)

        if _needs_js_rendering(body_text):
            rendered = _fetch_dom_with_local_browser(raw_url)
            if rendered:
                r_title_match = re.search(r"<title\b[^>]*>(.*?)</title>", rendered, flags=re.IGNORECASE | re.DOTALL)
                r_title = _strip_html_tags(r_title_match.group(1)) if r_title_match else title
                r_body = _strip_html_tags(rendered)
                if len(r_body) > len(body_text):
                    title, body_text = r_title, r_body

        combined = f"Title: {title}\n{body_text}" if title else body_text
        if not combined.strip():
            return f"No readable text extracted from '{raw_url}'."
        if len(combined) > capped:
            return f"{combined[:capped]}\n...[truncated to {capped} chars]"
        return combined

    @tool
    def run_shell(command: str, timeout: int = 30) -> str:
        """Execute a guarded Linux bash command without ``shell=True``.

        Returns exit code, stdout, and stderr (each truncated at 4000 chars).
        Dangerous destructive patterns, ``.env``, and ``~/.ssh`` are blocked.

        :param command: Bash command line to execute.
        :type command: str
        :param timeout: Execution timeout in seconds (clamped to ``1..120``).
        :type timeout: int
        :return: Structured command output or explicit error message.
        :rtype: str

        **Usage example**::

            run_shell.invoke({"command": "uname -a", "timeout": 10})
        """
        cmd = (command or "").strip()
        if not cmd:
            return "Shell command cannot be empty."
        blocked, reason = is_dangerous_shell_command(cmd)
        if blocked:
            return f"Blocked command: {reason}"

        clamped_timeout = max(1, min(int(timeout), 120))
        try:
            proc = subprocess.run(
                ["bash", "-c", cmd],
                capture_output=True,
                text=True,
                timeout=clamped_timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return f"Command timed out after {clamped_timeout}s."
        except OSError as err:
            return f"Command execution failed: {err}"

        out = proc.stdout or ""
        err = proc.stderr or ""
        if len(out) > _MAX_SHELL_OUTPUT_CHARS:
            out = f"{out[:_MAX_SHELL_OUTPUT_CHARS]}\n...[stdout truncated to {_MAX_SHELL_OUTPUT_CHARS} chars]"
        if len(err) > _MAX_SHELL_OUTPUT_CHARS:
            err = f"{err[:_MAX_SHELL_OUTPUT_CHARS]}\n...[stderr truncated to {_MAX_SHELL_OUTPUT_CHARS} chars]"

        parts = [f"Exit code: {proc.returncode}"]
        if out.strip():
            parts.append(f"STDOUT:\n{out.rstrip()}")
        if err.strip():
            parts.append(f"STDERR:\n{err.rstrip()}")
        return "\n".join(parts)

    @tool
    def file_manager(action: str, path: str = "", content: str = "", query: str = "") -> str:
        """Manage local files and directories safely with ``.env`` and ``~/.ssh`` protection.

        IMPORTANT: For ``mkdir`` or creating a new project when no explicit path was
        given by the user and no ``projects_dir`` is recorded in user memory, DO NOT
        invent a path — ask the user first.

        Supported actions: ``search``, ``list``, ``read``, ``write``, ``append``, ``mkdir``.

        :param action: Filesystem operation name.
        :type action: str
        :param path: Target file or directory path.
        :type path: str
        :param content: Text content for ``write`` or ``append``.
        :type content: str
        :param query: Search term for ``search``.
        :type query: str
        :return: Operation result or explicit error message.
        :rtype: str

        **Usage example**::

            file_manager.invoke({"action": "list", "path": "~/Documents"})
        """
        act = (action or "").strip().lower()

        if act == "search":
            needle = normalize_text(query or path)
            if not needle:
                return "Search query is required for file_manager action 'search'."
            root = Path(path.strip()).expanduser() if (query and path.strip()) else Path.home()
            if is_forbidden_path(root):
                return f"Access refused for security: '{root}'."
            if not root.is_dir():
                return f"Search directory not found: '{root}'."
            matches: list[str] = []
            deadline = time.monotonic() + _MAX_SEARCH_SECONDS
            timed_out = False
            for current_dir, dirnames, filenames in os.walk(root, followlinks=False):
                if time.monotonic() > deadline:
                    timed_out = True
                    break
                curr_path = Path(current_dir)
                dirnames[:] = [
                    d
                    for d in dirnames
                    if not d.startswith(".")
                    and d not in _SKIP_SEARCH_DIRS
                    and not is_forbidden_path(curr_path / d)
                ]
                for name in (*dirnames, *filenames):
                    candidate = curr_path / name
                    if is_forbidden_path(candidate):
                        continue
                    if needle in normalize_text(name):
                        matches.append(str(candidate))
                        if len(matches) >= 50:
                            break
                if len(matches) >= 50:
                    break
            if matches:
                suffix = "\n[search stopped at time budget]" if timed_out else ""
                return "\n".join(matches) + suffix
            if timed_out:
                return f"Search timed out after {_MAX_SEARCH_SECONDS:g}s in '{root}' with no matches."
            return f"No files matching '{query or path}' in '{root}'."

        if act == "list":
            target = Path(path.strip()).expanduser() if path.strip() else Path.cwd()
            if is_forbidden_path(target):
                return f"Access refused for security: '{target}'."
            if not target.is_dir():
                return f"Directory not found: '{target}'."
            try:
                entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
            except OSError as err:
                return f"Failed to list '{target}': {err}"
            lines: list[str] = []
            for entry in entries:
                if is_forbidden_path(entry):
                    continue
                if entry.is_symlink() and not entry.exists():
                    lines.append(f"[broken symlink] {entry.name}")
                    continue
                try:
                    if entry.is_dir():
                        lines.append(f"[dir] {entry.name}/")
                    else:
                        size = entry.stat().st_size
                        lines.append(f"[file] {entry.name} ({size} bytes)")
                except OSError:
                    lines.append(f"[unreadable] {entry.name}")
            return "\n".join(lines) if lines else f"Directory '{target}' is empty."

        if act == "read":
            if not path.strip():
                return "Path is required for file_manager action 'read'."
            target = Path(path.strip()).expanduser()
            if is_forbidden_path(target):
                return f"Access refused for security: '{path}'."
            if not target.is_file():
                return f"File not found: '{target}'."
            try:
                text = target.read_text(encoding="utf-8", errors="replace")
            except OSError as err:
                return f"Failed to read '{target}': {err}"
            if len(text) > _MAX_FILE_READ_CHARS:
                return f"{text[:_MAX_FILE_READ_CHARS]}\n...[truncated to {_MAX_FILE_READ_CHARS} chars]"
            return text

        if act in {"write", "append", "mkdir"}:
            if not path.strip():
                return f"Path is required for file_manager action '{act}'."
            target = Path(path.strip()).expanduser()
            if is_forbidden_path(target):
                return f"Access refused for security: '{path}'."
            try:
                if act == "mkdir":
                    target.mkdir(parents=True, exist_ok=True)
                    return f"Directory created: {target}"
                target.parent.mkdir(parents=True, exist_ok=True)
                mode = "w" if act == "write" else "a"
                with open(target, mode, encoding="utf-8") as handle:
                    handle.write(content)
                verb = "written" if act == "write" else "appended"
                return f"File {verb}: {target} ({len(content)} chars)."
            except OSError as err:
                return f"File operation '{act}' failed for '{target}': {err}"

        return f"Unknown file_manager action '{action}'. Use: search, list, read, write, append, mkdir."

    @tool
    def system_diagnostics() -> str:
        """Collect live hardware and OS telemetry (CPU, RAM, swap, disk, battery, GPU, network, uptime).

        :return: Multi-line system telemetry report.
        :rtype: str

        **Usage example**::

            report = system_diagnostics.invoke({})
        """
        lines: list[str] = []

        try:
            cpu_pct = psutil.cpu_percent(interval=0.1)
            phys = psutil.cpu_count(logical=False) or 0
            logi = psutil.cpu_count(logical=True) or 0
            load_txt = ""
            if hasattr(os, "getloadavg"):
                l1, l5, l15 = os.getloadavg()
                load_txt = f", load {l1:.2f}/{l5:.2f}/{l15:.2f}"
            lines.append(f"CPU: {cpu_pct:.1f}% ({phys} physical / {logi} logical cores{load_txt})")
        except Exception as err:
            lines.append(f"CPU: error ({err})")

        try:
            vm = psutil.virtual_memory()
            sw = psutil.swap_memory()
            gb = 1024**3
            lines.append(
                f"RAM: {vm.used / gb:.2f}/{vm.total / gb:.2f} GiB ({vm.percent:.1f}%) | "
                f"Swap: {sw.used / gb:.2f}/{sw.total / gb:.2f} GiB ({sw.percent:.1f}%)"
            )
        except Exception as err:
            lines.append(f"RAM: error ({err})")

        try:
            dk = psutil.disk_usage("/")
            gb = 1024**3
            lines.append(f"Disk (/): {dk.used / gb:.1f}/{dk.total / gb:.1f} GiB ({dk.percent:.1f}%)")
        except Exception as err:
            lines.append(f"Disk (/): error ({err})")

        try:
            bat = psutil.sensors_battery()
            if bat is None:
                lines.append("Battery: N/A")
            else:
                state = "plugged" if bat.power_plugged else "discharging"
                lines.append(f"Battery: {bat.percent:.0f}% ({state})")
        except Exception as err:
            lines.append(f"Battery: error ({err})")

        if shutil.which("nvidia-smi"):
            try:
                proc = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    gpu_rows = [row.strip() for row in proc.stdout.strip().splitlines() if row.strip()]
                    lines.append("GPU: " + " | ".join(gpu_rows))
                else:
                    lines.append("GPU: N/A")
            except (OSError, subprocess.SubprocessError) as err:
                lines.append(f"GPU: error ({err})")
        else:
            lines.append("GPU: N/A")

        try:
            net = psutil.net_io_counters()
            ifaces = sorted(name for name, st in psutil.net_if_stats().items() if st.isup)
            mb = 1024**2
            lines.append(
                f"Network: sent {net.bytes_sent / mb:.1f} MiB, recv {net.bytes_recv / mb:.1f} MiB | "
                f"Active: {', '.join(ifaces) if ifaces else 'none'}"
            )
        except Exception as err:
            lines.append(f"Network: error ({err})")

        try:
            uptime_sec = max(0, int(time.time() - psutil.boot_time()))
            days, rem = divmod(uptime_sec, 86400)
            hours, rem = divmod(rem, 3600)
            minutes = rem // 60
            lines.append(f"Uptime: {days}d {hours}h {minutes}m")
        except Exception as err:
            lines.append(f"Uptime: error ({err})")

        return "\n".join(lines)

    @tool
    def desktop_control(action: str, target: str = "", value: str = "") -> str:
        """Control desktop apps, media, volume, brightness, notifications, clipboard, and screenshots.

        Supported actions: ``open``, ``play_media``, ``media``, ``volume``, ``brightness``,
        ``notify``, ``clipboard_read``, ``clipboard_write``, ``screenshot``.

        :param action: Desktop control operation name.
        :type action: str
        :param target: Primary target or sub-command.
        :type target: str
        :param value: Optional argument value.
        :type value: str
        :return: Action confirmation or explicit error message.
        :rtype: str

        **Usage example**::

            desktop_control.invoke({"action": "volume", "value": "60"})
        """
        act = (action or "").strip().lower()

        if act == "open":
            item = (target or value).strip()
            if not item:
                return "Target app name or URL is required for 'open'."
            is_url = item.startswith(("http://", "https://"))
            if not is_url and is_forbidden_path(Path(item)):
                return f"Access refused for security: '{item}'."
            try:
                if is_url:
                    if not shutil.which("xdg-open"):
                        return "Cannot open URL: xdg-open is not installed."
                    subprocess.Popen(
                        ["xdg-open", item],
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return f"Opened URL: {item}"
                resolved_bin = shutil.which(item)
                if resolved_bin:
                    subprocess.Popen(
                        [resolved_bin],
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return f"Launched application: {item}"
                if shutil.which("xdg-open"):
                    subprocess.Popen(
                        ["xdg-open", item],
                        start_new_session=True,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    return f"Opened target: {item}"
                return f"Unable to open '{item}': executable not found and xdg-open unavailable."
            except OSError as err:
                return f"Failed to open '{item}': {err}"

        if act == "play_media":
            media_target = (target or value).strip()
            if not media_target:
                return "Media file path or URL is required for 'play_media'."
            if not media_target.startswith(("http://", "https://")) and is_forbidden_path(Path(media_target)):
                return f"Access refused for security: '{media_target}'."
            player = "vlc" if shutil.which("vlc") else ("xdg-open" if shutil.which("xdg-open") else "")
            if not player:
                return "No media player available (install vlc or xdg-open)."
            try:
                subprocess.Popen(
                    [player, media_target],
                    start_new_session=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                return f"Started media playback with {player}: {media_target}"
            except OSError as err:
                return f"Failed to start media playback: {err}"

        if act == "media":
            cmd_arg = (target or value or "status").strip().lower()
            if cmd_arg not in _PLAYERCTL_ALLOWED:
                allowed = ", ".join(sorted(_PLAYERCTL_ALLOWED))
                return f"Invalid media action '{cmd_arg}'. Allowed: {allowed}."
            if not shutil.which("playerctl"):
                return "Media control unavailable: playerctl is not installed."
            proc, err = _run_subprocess_safe(["playerctl", cmd_arg], timeout=5.0)
            if err or proc is None:
                return f"playerctl '{cmd_arg}' failed: {err}"
            if proc.returncode != 0:
                return f"playerctl '{cmd_arg}' failed: {(proc.stderr or proc.stdout).strip()}"
            return proc.stdout.strip() or f"Media action '{cmd_arg}' executed."

        if act == "volume":
            return _run_volume_control(target, value)

        if act == "brightness":
            return _run_brightness_control(target, value)

        if act == "notify":
            if not shutil.which("notify-send"):
                return "Notifications unavailable: notify-send is not installed."
            title = target.strip() or "JARVIS"
            body = value.strip() or target.strip()
            if not body:
                return "Notification message cannot be empty."
            proc, err = _run_subprocess_safe(["notify-send", title, body], timeout=5.0)
            if err or proc is None:
                return f"Notification failed: {err}"
            if proc.returncode != 0:
                return f"Notification failed: {(proc.stderr or proc.stdout).strip()}"
            return f"Notification sent: {title} - {body}"

        if act == "clipboard_read":
            return _run_clipboard("read", "")

        if act == "clipboard_write":
            return _run_clipboard("write", value or target)

        if act == "screenshot":
            try:
                saved = capture_screen(target.strip() or None)
                return f"Screenshot saved to {saved}"
            except (PermissionError, RuntimeError) as err:
                return f"Screenshot failed: {err}"

        return (
            f"Unknown desktop_control action '{action}'. Use: open, play_media, media, volume, "
            "brightness, notify, clipboard_read, clipboard_write, screenshot."
        )

    @tool
    def vision(
        action: str = "screen",
        question: str = "Describe precisely what is shown on screen.",
        image_path: str = "",
    ) -> str:
        """Inspect the current screen or a local image using an Ollama vision model.

        :param action: ``"screen"`` to capture and analyze the desktop, or ``"image"`` for a local file.
        :type action: str
        :param question: Visual analysis question.
        :type question: str
        :param image_path: Local file path when ``action="image"``.
        :type image_path: str
        :return: Vision model response or explicit error message.
        :rtype: str

        **Usage example**::

            vision.invoke({"action": "screen", "question": "What app is open?"})
        """
        act = (action or "screen").strip().lower()
        if act == "screen":
            captured: Path | None = None
            try:
                captured = capture_screen()
                return analyze_image_with_ollama(captured, question)
            except (PermissionError, FileNotFoundError, RuntimeError) as err:
                return f"Vision screen analysis failed: {err}"
            finally:
                if captured is not None and captured.exists():
                    try:
                        captured.unlink()
                    except OSError:
                        pass

        if act == "image":
            raw_path = (image_path or "").strip()
            if not raw_path:
                return "image_path is required for vision action 'image'."
            target = Path(raw_path).expanduser()
            if is_forbidden_path(target):
                return f"Access refused for security: '{raw_path}'."
            try:
                return analyze_image_with_ollama(target, question)
            except (PermissionError, FileNotFoundError, RuntimeError) as err:
                return f"Vision image analysis failed: {err}"

        return f"Unknown vision action '{action}'. Use: screen, image."

    @tool
    def get_news(category: str = "world", topic: str = "", limit: int = 5) -> str:
        """Fetch live world news, developer tech news, or French Wikipedia summaries.

        :param category: ``"world"``, ``"tech"``, or ``"wikipedia"``.
        :type category: str
        :param topic: Optional focus topic or required Wikipedia article subject.
        :type topic: str
        :param limit: Maximum number of news headlines (clamped to ``1..10``).
        :type limit: int
        :return: Formatted news headlines, Wikipedia summary, or explicit error message.
        :rtype: str

        **Usage example**::

            get_news.invoke({"category": "tech", "limit": 5})
        """
        cat = (category or "world").strip().lower()
        capped = max(1, min(int(limit), 10))
        clean_topic = (topic or "").strip()

        if cat == "world":
            query = normalize_search_query(clean_topic) if clean_topic else _WORLD_NEWS_DEFAULT_QUERY
            try:
                items = fetch_rss_news(query, limit=capped)
            except RuntimeError as err:
                return f"World news unavailable: {err}"
            if not items:
                return f"No world news found for '{query}'."
            return "\n".join(
                f"{idx}. {item['title']} ({item['source'] or 'News'}, {item['published']}) {item['link']}".strip()
                for idx, item in enumerate(items, 1)
            )

        if cat == "tech":
            query = f"{clean_topic} Linux Docker Python Django" if clean_topic else _TECH_NEWS_DEFAULT_QUERY
            try:
                items = fetch_rss_news(query, limit=capped)
            except RuntimeError as err:
                return f"Tech news unavailable: {err}"
            if not items:
                return f"No tech news found for '{query}'."
            return "\n".join(
                f"{idx}. {item['title']} ({item['source'] or 'Tech'}, {item['published']}) {item['link']}".strip()
                for idx, item in enumerate(items, 1)
            )

        if cat == "wikipedia":
            if not clean_topic:
                return "Topic is required for get_news category 'wikipedia'."
            headers = {"User-Agent": _HTTP_USER_AGENT}
            slug = quote(clean_topic.replace(" ", "_"), safe="")
            summary_url = f"https://fr.wikipedia.org/api/rest_v1/page/summary/{slug}"
            try:
                resp = requests.get(summary_url, headers=headers, timeout=10)
                if resp.status_code == 404:
                    search_resp = requests.get(
                        "https://fr.wikipedia.org/w/api.php",
                        params={
                            "action": "opensearch",
                            "search": clean_topic,
                            "limit": 3,
                            "format": "json",
                        },
                        headers=headers,
                        timeout=10,
                    )
                    search_resp.raise_for_status()
                    payload = search_resp.json()
                    titles = payload[1] if isinstance(payload, list) and len(payload) > 1 else []
                    if not titles:
                        return f"No French Wikipedia article found for '{clean_topic}'."
                    matched_slug = quote(str(titles[0]).replace(" ", "_"), safe="")
                    resp = requests.get(
                        f"https://fr.wikipedia.org/api/rest_v1/page/summary/{matched_slug}",
                        headers=headers,
                        timeout=10,
                    )
                resp.raise_for_status()
                data = resp.json()
            except (requests.RequestException, ValueError) as err:
                return f"Wikipedia lookup failed for '{clean_topic}': {err}"

            title = str(data.get("title") or clean_topic)
            extract = str(data.get("extract") or "").strip()
            page_url = str(((data.get("content_urls") or {}).get("desktop") or {}).get("page") or "")
            if not extract:
                return f"No summary text available on French Wikipedia for '{title}'."
            return f"{title}: {extract}" + (f"\nSource: {page_url}" if page_url else "")

        return f"Unknown get_news category '{category}'. Use: world, tech, wikipedia."

    @tool
    def get_weather(city: str = "") -> str:
        """Fetch live weather from ``wttr.in`` with IP auto-location when ``city`` is empty.

        :param city: Optional city name; leave empty to auto-detect the user's location.
        :type city: str
        :return: Concise live weather summary or explicit error message.
        :rtype: str

        **Usage example**::

            get_weather.invoke({"city": ""})
        """
        clean_city = (city or "").strip()
        fmt = "%l:+%C,+%t+(ressenti+%f),+vent+%w,+humidite+%h"
        if clean_city:
            url = f"https://wttr.in/{quote(clean_city, safe='')}?format={fmt}&lang=fr"
        else:
            url = f"https://wttr.in/?format={fmt}&lang=fr"

        try:
            resp = requests.get(url, headers={"User-Agent": _HTTP_USER_AGENT}, timeout=10)
            resp.raise_for_status()
            text = re.sub(r"\s+", " ", resp.text).strip()
        except requests.RequestException as err:
            return f"Weather lookup failed: {err}"

        if not text or "<html" in text.lower():
            return f"Weather service returned an invalid response for '{clean_city or 'auto-location'}'."
        return text

    @tool
    def calculate_and_time(expression: str = "") -> str:
        """Return exact current local date/time (with ISO-8601) or safely evaluate math.

        :param expression: Optional math expression; empty returns current local date and time.
        :type expression: str
        :return: Formatted date/time string or math evaluation result.
        :rtype: str

        **Usage example**::

            calculate_and_time.invoke({"expression": "sqrt(144) * 3"})
        """
        clean_expr = (expression or "").strip()
        if not clean_expr:
            now = datetime.now().astimezone()
            return f"{now.strftime('%A %Y-%m-%d %H:%M:%S %Z')} (ISO: {now.isoformat(timespec='seconds')})"
        try:
            result = safe_eval_math(clean_expr)
            return f"{clean_expr} = {result}"
        except ValueError as err:
            return f"Math error: {err}"

    @tool
    def personal_memory(
        action: str,
        key: str = "",
        value: str = "",
        category: str = "",
        query: str = "",
    ) -> str:
        """Manage personal long-term facts and persistent local quick notes.

        Supported actions: ``remember``, ``recall``, ``forget``, ``list``,
        ``note_add``, ``note_list``, ``note_delete``, ``note_clear``.

        :param action: Memory or note operation name.
        :type action: str
        :param key: Fact key for ``remember`` or ``forget``.
        :type key: str
        :param value: Fact value for ``remember`` or note content/index for note actions.
        :type value: str
        :param category: Optional fact category (defaults to ``"general"`` on ``remember``).
        :type category: str
        :param query: Search query for ``recall``.
        :type query: str
        :return: Operation result or explicit error message.
        :rtype: str

        **Usage example**::

            personal_memory.invoke({"action": "remember", "key": "city", "value": "Kinshasa"})
        """
        act = (action or "").strip().lower()
        cat_filter = (category or "").strip()

        try:
            if act == "remember":
                eff_cat = (category or "").strip() or "general"
                stored = memory_store.remember(eff_cat, key, value)
                if hasattr(stored, "category") and hasattr(stored, "key") and hasattr(stored, "value"):
                    return f"Remembered [{stored.category}] {stored.key}: {stored.value}"
                return f"Remembered [{eff_cat}] {key}: {value}"

            if act == "recall":
                facts = memory_store.recall(query=query or key, category=cat_filter)
                return _format_memory_facts(facts)

            if act == "list":
                facts = memory_store.list_all(category=cat_filter)
                return _format_memory_facts(facts)

            if act == "forget":
                target_key = key or query
                deleted = memory_store.forget(key=target_key, category=cat_filter)
                return f"Deleted {deleted} memory entry(ies) for '{target_key}'."

            notes_file = _active_notes_path()
            if act == "note_add":
                text = (value or key).strip()
                if not text:
                    return "Note content cannot be empty."
                notes = _load_notes(notes_file)
                notes.append({"timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "note": text})
                _save_notes(notes_file, notes)
                return f"Note #{len(notes)} saved: {text}"

            if act == "note_list":
                notes = _load_notes(notes_file)
                if not notes:
                    return "No notes recorded."
                return "\n".join(
                    f"{idx}. [{entry.get('timestamp', '')}] {entry.get('note', '')}"
                    for idx, entry in enumerate(notes, 1)
                )

            if act == "note_delete":
                raw_idx = (value or key).strip()
                try:
                    idx = int(raw_idx)
                except ValueError:
                    return f"Invalid note index '{raw_idx}': provide a 1-based integer."
                notes = _load_notes(notes_file)
                if idx < 1 or idx > len(notes):
                    return f"Note index {idx} out of range (1..{len(notes)})."
                removed = notes.pop(idx - 1)
                _save_notes(notes_file, notes)
                return f"Deleted note #{idx}: {removed.get('note', '')}"

            if act == "note_clear":
                _save_notes(notes_file, [])
                return "All notes cleared."

            return (
                f"Unknown personal_memory action '{action}'. Use: remember, recall, forget, list, "
                "note_add, note_list, note_delete, note_clear."
            )
        except Exception as err:
            logger.error("personal_memory failed (%s): %s", act, err)
            return f"Personal memory error: {err}"

    @tool
    def schedule_manager(action: str, when: str = "", message: str = "", item_id: int = 0) -> str:
        """Manage countdown timers and scheduled reminders.

        Supported actions: ``set_timer``, ``set_reminder``, ``list``, ``cancel``.

        :param action: Scheduler operation name.
        :type action: str
        :param when: Countdown seconds for ``set_timer`` or time string for ``set_reminder``.
        :type when: str
        :param message: Timer label or reminder message.
        :type message: str
        :param item_id: Numeric item identifier for ``cancel``.
        :type item_id: int
        :return: Confirmation, formatted schedule list, or explicit error message.
        :rtype: str

        **Usage example**::

            schedule_manager.invoke({"action": "set_timer", "when": "300", "message": "Tea"})
        """
        act = (action or "").strip().lower()
        try:
            if act == "set_timer":
                seconds = float(when.strip())
                label = message.strip() or "Timer"
                item = scheduler.add_timer(seconds, label=label)
                when_str = (
                    datetime.fromtimestamp(float(item.trigger_at)).strftime("%Y-%m-%d %H:%M:%S")
                    if hasattr(item, "trigger_at")
                    else ""
                )
                suffix = f" (triggers at {when_str})" if when_str else ""
                return f"Timer '{label}' set for {seconds:g}s{suffix}."

            if act == "set_reminder":
                item = scheduler.add_reminder(message=message, when=when)
                when_str = (
                    datetime.fromtimestamp(float(item.trigger_at)).strftime("%Y-%m-%d %H:%M:%S")
                    if hasattr(item, "trigger_at")
                    else when
                )
                return f"Reminder scheduled for {when_str}: {message}"

            if act == "list":
                return _format_scheduled_items(scheduler.list_items())

            if act == "cancel":
                ok = scheduler.cancel(int(item_id))
                return f"Cancelled scheduled item #{item_id}." if ok else f"Scheduled item #{item_id} not found."

            return f"Unknown schedule_manager action '{action}'. Use: set_timer, set_reminder, list, cancel."
        except Exception as err:
            logger.error("schedule_manager failed (%s): %s", act, err)
            return f"Scheduler error: {err}"

    @tool
    def switch_ai_model(provider: str, model: str = "") -> str:
        """Transactionally switch the active LLM provider or model at runtime.

        Supported providers: ``ollama``, ``gemini``, ``claude`` (``anthropic``),
        ``openai`` (``chatgpt``), ``openrouter``, ``groq``, ``mistral``, ``deepseek``.

        :param provider: Target provider name.
        :type provider: str
        :param model: Optional specific model name; blank uses provider default.
        :type model: str
        :return: Confirmation or explicit error message.
        :rtype: str

        **Usage example**::

            switch_ai_model.invoke({"provider": "claude", "model": "claude-sonnet-4-5"})
        """
        clean_provider = (provider or "").strip().lower()
        if not clean_provider:
            return "Provider name is required to switch AI model."
        try:
            result = model_manager.switch(provider=clean_provider, model=(model or "").strip() or None)
            if isinstance(result, tuple) and len(result) == 2:
                return f"Switched AI model to {result[0]} ({result[1]})."
            return f"Switched AI model to {clean_provider}."
        except Exception as err:
            logger.error("switch_ai_model failed: %s", err)
            return f"Failed to switch AI model: {err}"

    return [
        web_search,
        fetch_webpage,
        run_shell,
        file_manager,
        system_diagnostics,
        desktop_control,
        vision,
        get_news,
        get_weather,
        calculate_and_time,
        personal_memory,
        schedule_manager,
        switch_ai_model,
    ]
