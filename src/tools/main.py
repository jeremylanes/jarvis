"""
Tool definitions for the JARVIS agent.

This module provides atomic tools available for invocation by the LangChain JARVIS agent,
including time lookup, system resource monitoring, mathematical evaluation,
live weather inquiries, note management, desktop app launching, recursive file search,
directory listing, file reading, and media playback (e.g. VLC).

**Usage example**::

    from tools.main import ALL_TOOLS, search_files, play_media

    results = search_files.invoke({"query": "Pirates", "search_directory": "~/Videos"})
    play_res = play_media.invoke({"file_path": "/path/to/movie.mkv", "player": "vlc"})
"""

import json
import logging
import math
import os
import subprocess
import unicodedata
import webbrowser
from datetime import datetime
from pathlib import Path

import psutil
import requests
from langchain_core.tools import tool

logger = logging.getLogger(__name__)
NOTES_FILE = Path.home() / ".jarvis_notes.json"


def _normalize_text(text: str) -> str:
    """
    Normalize text by stripping diacritics and converting to lowercase.

    :param text: Input string to normalize.
    :type text: str
    :return: Normalized ASCII-like lowercase string.
    :rtype: str

    **Usage example**::

        from tools.main import _normalize_text

        clean = _normalize_text("Caraïbes")
    """
    nfd = unicodedata.normalize("NFD", text.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


@tool
def current_time() -> str:
    """
    Return the current local date, time, and day of the week.

    :return: Current date and time formatted in human-readable and ISO format.
    :rtype: str

    **Usage example**::

        from tools.main import current_time

        time_str = current_time.invoke({})
        print(time_str)
    """
    now = datetime.now()
    return now.strftime("%A %d %B %Y, %H:%M:%S (ISO: %Y-%m-%dT%H:%M:%S)")


@tool
def system_metrics() -> str:
    """
    Retrieve real-time computer hardware and OS performance metrics.

    Provides CPU utilization percentage, RAM usage (used vs total in GB),
    disk storage availability, and battery status.

    :return: Formatted system performance metrics string.
    :rtype: str

    **Usage example**::

        from tools.main import system_metrics

        stats = system_metrics.invoke({})
        print(stats)
    """
    cpu = psutil.cpu_percent(interval=0.1)
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")

    mem_used_gb = mem.used / (1024 ** 3)
    mem_total_gb = mem.total / (1024 ** 3)
    disk_free_gb = disk.free / (1024 ** 3)
    disk_total_gb = disk.total / (1024 ** 3)

    battery_info = ""
    try:
        battery = psutil.sensors_battery()
        if battery:
            plugged = "charging" if battery.power_plugged else "discharging"
            battery_info = f", Battery: {battery.percent:.0f}% ({plugged})"
    except Exception:
        pass

    return (
        f"CPU Load: {cpu:.1f}%, RAM: {mem.percent:.1f}% ({mem_used_gb:.1f}/{mem_total_gb:.1f} GB), "
        f"Disk: {disk.percent:.1f}% used (Free: {disk_free_gb:.1f}/{disk_total_gb:.1f} GB){battery_info}"
    )


@tool
def calculate(expression: str) -> str:
    """
    Safely evaluate a mathematical or arithmetic expression.

    Supports arithmetic operations, powers, roots, trigonometry, logarithms,
    and constants such as pi and e.

    :param expression: Mathematical expression string (e.g. ``"sqrt(144) * 2 + 5"``).
    :type expression: str
    :return: Calculation result or error description.
    :rtype: str

    **Usage example**::

        from tools.main import calculate

        result = calculate.invoke({"expression": "2 ** 10 + sqrt(64)"})
        print(result)
    """
    safe_dict = {
        "abs": abs,
        "round": round,
        "min": min,
        "max": max,
        "sum": sum,
        "pow": pow,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "exp": math.exp,
        "factorial": math.factorial,
        "pi": math.pi,
        "e": math.e,
    }
    try:
        res = eval(expression, {"__builtins__": {}}, safe_dict)
        return str(res)
    except Exception as err:
        return f"Calculation error: {err}"


@tool
def get_weather(city: str = "Paris") -> str:
    """
    Fetch current live weather conditions and temperature for a given city.

    :param city: Name of the target city (defaults to ``"Paris"``).
    :type city: str
    :return: Weather condition summary, temperature, wind, and humidity.
    :rtype: str

    **Usage example**::

        from tools.main import get_weather

        weather = get_weather.invoke({"city": "Tokyo"})
        print(weather)
    """
    city_clean = city.strip() or "Paris"
    url = f"https://wttr.in/{city_clean}?format=%l:+%c+%t,+Wind:+%w,+Humidity:+%h"
    try:
        response = requests.get(url, timeout=4)
        if response.status_code == 200 and response.text.strip():
            return response.text.strip()
        return f"Could not retrieve weather for {city_clean} (HTTP {response.status_code})."
    except Exception as err:
        return f"Weather service unavailable for {city_clean}: {err}"


@tool
def manage_notes(action: str, content: str = "") -> str:
    """
    Manage persistent quick text notes stored locally.

    Supported actions:
    - ``"add"``: Append a new note with a timestamp.
    - ``"list"``: Retrieve all saved notes.
    - ``"clear"``: Remove all recorded notes.

    :param action: Operation to perform (``"add"``, ``"list"``, or ``"clear"``).
    :type action: str
    :param content: Note text content to append when action is ``"add"``.
    :type content: str
    :return: Operation confirmation or list of saved notes.
    :rtype: str

    **Usage example**::

        from tools.main import manage_notes

        manage_notes.invoke({"action": "add", "content": "Buy coffee"})
        notes = manage_notes.invoke({"action": "list"})
        print(notes)
    """
    action_clean = action.strip().lower()
    notes: list[dict[str, str]] = []

    if NOTES_FILE.exists():
        try:
            with open(NOTES_FILE, "r", encoding="utf-8") as f:
                notes = json.load(f)
        except Exception:
            notes = []

    if action_clean == "add":
        if not content.strip():
            return "Note content cannot be empty."
        entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "note": content.strip(),
        }
        notes.append(entry)
        try:
            with open(NOTES_FILE, "w", encoding="utf-8") as f:
                json.dump(notes, f, ensure_ascii=False, indent=2)
            return f"Note saved successfully: \"{content.strip()}\""
        except Exception as err:
            return f"Failed to save note: {err}"

    elif action_clean == "list":
        if not notes:
            return "No notes recorded yet, Mr."
        formatted = [f"{i+1}. [{n.get('timestamp')}] {n.get('note')}" for i, n in enumerate(notes)]
        return "\n".join(formatted)

    elif action_clean == "clear":
        try:
            with open(NOTES_FILE, "w", encoding="utf-8") as f:
                json.dump([], f)
            return "All notes have been cleared, Mr."
        except Exception as err:
            return f"Failed to clear notes: {err}"

    return f"Unknown note action: '{action}'. Available actions: add, list, clear."


@tool
def open_app_or_url(target: str) -> str:
    """
    Open a desktop application, local file path, or web URL on the user's computer.

    :param target: Application name (e.g. ``"firefox"``, ``"code"``), local file, or URL.
    :type target: str
    :return: Confirmation message stating whether the target was launched.
    :rtype: str

    **Usage example**::

        from tools.main import open_app_or_url

        res = open_app_or_url.invoke({"target": "https://github.com"})
        print(res)
    """
    target_clean = target.strip()
    if not target_clean:
        return "Target cannot be empty."

    if target_clean.startswith(("http://", "https://")):
        webbrowser.open(target_clean)
        return f"Opening {target_clean} in default browser, Mr."

    try:
        subprocess.Popen([target_clean], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return f"Launching {target_clean}, Mr."
    except Exception:
        try:
            subprocess.Popen(["xdg-open", target_clean], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Opening {target_clean}, Mr."
        except Exception as err:
            return f"Unable to launch {target_clean}: {err}"


@tool
def search_files(query: str, search_directory: str = "") -> str:
    """
    Recursively search for files or folders matching a query keyword or pattern.

    Searches within the specified directory or across standard user locations
    (Videos, Downloads, Documents, Music, Desktop, and Home).

    :param query: Filename keyword or search term (e.g. ``"Pirates"`` or ``"Avengers"``).
    :type query: str
    :param search_directory: Directory to search inside (e.g. ``"~/Videos"``, ``"Videos"``).
        Defaults to searching standard user home directories.
    :type search_directory: str
    :return: Formatted list of matching absolute file paths found on the filesystem.
    :rtype: str

    **Usage example**::

        from tools.main import search_files

        results = search_files.invoke({"query": "Pirates", "search_directory": "~/Videos"})
        print(results)
    """
    query_clean = query.strip()
    if not query_clean:
        return "Search query cannot be empty."

    search_dirs: list[Path] = []
    if search_directory.strip():
        base = Path(search_directory.strip()).expanduser()
        if not base.exists():
            base = Path.home() / search_directory.strip()
        if base.exists():
            search_dirs = [base]
        else:
            search_dirs = [Path.home()]
    else:
        search_dirs = [
            Path.home() / "Videos",
            Path.home() / "Vidéos",
            Path.home() / "Downloads",
            Path.home() / "Téléchargements",
            Path.home() / "Documents",
            Path.home() / "Music",
            Path.home() / "Musique",
            Path.home() / "Desktop",
            Path.home(),
        ]

    norm_tokens = [_normalize_text(t) for t in query_clean.split() if len(t) > 1]
    if not norm_tokens:
        norm_tokens = [_normalize_text(query_clean)]

    matches: list[Path] = []
    seen: set[Path] = set()

    for s_dir in search_dirs:
        if not s_dir.exists():
            continue
        try:
            for root, dirs, files in os.walk(s_dir):
                dirs[:] = [
                    d for d in dirs
                    if not d.startswith(".")
                    and d not in {"node_modules", "__pycache__", ".venv", "venv", ".git"}
                ]
                for fname in files:
                    if fname.startswith("."):
                        continue
                    full_path = Path(root) / fname
                    if full_path in seen:
                        continue
                    norm_path = _normalize_text(str(full_path))
                    norm_name = _normalize_text(fname)
                    if all(tok in norm_path or tok in norm_name for tok in norm_tokens):
                        matches.append(full_path)
                        seen.add(full_path)
                        if len(matches) >= 20:
                            break
                if len(matches) >= 20:
                    break
        except Exception as err:
            logger.debug("Error during walk in %s: %s", s_dir, err)
            continue
        if matches:
            break

    if not matches:
        return f"No files found matching '{query_clean}'."

    formatted = [f"{i+1}. {p}" for i, p in enumerate(matches)]
    return f"Found {len(matches)} matching file(s):\n" + "\n".join(formatted)


@tool
def list_directory(directory_path: str = "") -> str:
    """
    List files and folders inside a specified directory.

    :param directory_path: Absolute or relative directory path (defaults to user home directory ``"~"``).
    :type directory_path: str
    :return: Formatted list of subfolders and files with size or item counts.
    :rtype: str

    **Usage example**::

        from tools.main import list_directory

        contents = list_directory.invoke({"directory_path": "~/Videos"})
        print(contents)
    """
    path_str = directory_path.strip()
    target = Path(path_str).expanduser() if path_str else Path.home()
    if not target.exists():
        target = Path.home() / path_str
        if not target.exists():
            return f"Directory not found: '{directory_path}'."

    if not target.is_dir():
        return f"'{target}' is a file, not a directory."

    try:
        entries = sorted(target.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        visible = [e for e in entries if not e.name.startswith(".")]
        if not visible:
            return f"Directory '{target}' is empty."

        lines = []
        for e in visible[:50]:
            if e.is_dir():
                lines.append(f"📁 [DIR]  {e.name}/")
            else:
                size_mb = e.stat().st_size / (1024 * 1024)
                if size_mb >= 1.0:
                    lines.append(f"📄 [FILE] {e.name} ({size_mb:.1f} MB)")
                else:
                    lines.append(f"📄 [FILE] {e.name} ({e.stat().st_size / 1024:.1f} KB)")

        total = len(visible)
        return f"Contents of {target} ({total} items):\n" + "\n".join(lines)
    except Exception as err:
        return f"Error listing directory '{target}': {err}"


@tool
def read_file(file_path: str, max_lines: int = 100) -> str:
    """
    Read the textual content of a local file.

    :param file_path: Path to the file to read.
    :type file_path: str
    :param max_lines: Maximum number of lines to read (defaults to 100).
    :type max_lines: int
    :return: Content of the file or error description.
    :rtype: str

    **Usage example**::

        from tools.main import read_file

        content = read_file.invoke({"file_path": "~/Documents/notes.txt"})
        print(content)
    """
    target = Path(file_path.strip()).expanduser()
    if not target.exists():
        target = Path.home() / file_path.strip()
        if not target.exists():
            return f"File not found: '{file_path}'."

    if target.is_dir():
        return f"'{target}' is a directory, not a readable file. Use list_directory instead."

    try:
        with open(target, "r", encoding="utf-8", errors="replace") as f:
            lines = [f.readline() for _ in range(max_lines)]
        return "".join(lines).strip() or "(Empty file)"
    except Exception as err:
        return f"Error reading file '{target}': {err}"


@tool
def play_media(file_path: str, player: str = "vlc") -> str:
    """
    Play an audio or video media file with a media player (e.g. VLC).

    :param file_path: Absolute or relative path to the media file to play.
    :type file_path: str
    :param player: Media player executable command to use (defaults to ``"vlc"``).
    :type player: str
    :return: Confirmation of media playback launch.
    :rtype: str

    **Usage example**::

        from tools.main import play_media

        res = play_media.invoke({"file_path": "/path/to/movie.mkv", "player": "vlc"})
        print(res)
    """
    path_str = file_path.strip().strip("'\"")
    target = Path(path_str).expanduser()
    if not target.exists():
        target = Path.home() / path_str
        if not target.exists():
            return f"Media file not found at '{file_path}'."

    player_cmd = player.strip() or "vlc"
    try:
        subprocess.Popen(
            [player_cmd, str(target)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return f"Playing '{target.name}' with {player_cmd}, Mr."
    except FileNotFoundError:
        try:
            subprocess.Popen(
                ["xdg-open", str(target)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            return f"Playing '{target.name}' with default system player, Mr."
        except Exception as err:
            return f"Failed to launch media player: {err}"
    except Exception as err:
        return f"Error launching {player_cmd} for '{target.name}': {err}"


ALL_TOOLS = [
    current_time,
    system_metrics,
    calculate,
    get_weather,
    manage_notes,
    open_app_or_url,
    search_files,
    list_directory,
    read_file,
    play_media,
]
