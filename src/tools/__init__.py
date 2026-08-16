"""
JARVIS Agent Tools package.

Exports all atomic modular tools available for the JARVIS LangChain agent.

**Usage example**::

    from tools import ALL_TOOLS, search_files, play_media

    print(f"Loaded {len(ALL_TOOLS)} tools.")
"""

from tools.main import (
    ALL_TOOLS,
    calculate,
    current_time,
    get_weather,
    list_directory,
    manage_notes,
    open_app_or_url,
    play_media,
    read_file,
    search_files,
    system_metrics,
)

__all__ = [
    "ALL_TOOLS",
    "current_time",
    "system_metrics",
    "calculate",
    "get_weather",
    "manage_notes",
    "open_app_or_url",
    "search_files",
    "list_directory",
    "read_file",
    "play_media",
]
