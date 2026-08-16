"""
JARVIS Agent Tools package.

Exports all modular tools available for the JARVIS LangChain agent.

**Usage example**::

    from tools import ALL_TOOLS, current_time, system_metrics

    print(f"Loaded {len(ALL_TOOLS)} tools.")
"""

from tools.main import (
    ALL_TOOLS,
    calculate,
    current_time,
    get_weather,
    manage_notes,
    open_app_or_url,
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
]
