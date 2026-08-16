"""
Tool definitions for the JARVIS agent.

This module provides tools available for invocation by the LangChain JARVIS agent,
including time lookup, system resource monitoring, mathematical evaluation,
live weather inquiries, note management, and desktop application launching.

**Usage example**::

    from tools.main import ALL_TOOLS, current_time, system_metrics

    time_info = current_time.invoke({})
    sys_info = system_metrics.invoke({})
"""

import json
import math
import subprocess
import webbrowser
from datetime import datetime
from pathlib import Path

import psutil
import requests
from langchain_core.tools import tool

NOTES_FILE = Path.home() / ".jarvis_notes.json"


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


ALL_TOOLS = [
    current_time,
    system_metrics,
    calculate,
    get_weather,
    manage_notes,
    open_app_or_url,
]
