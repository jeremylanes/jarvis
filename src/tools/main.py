"""
Tool definitions for the JARVIS agent.

This module provides tools available for invocation by the LangChain JARVIS agent.

**Usage example**::

    from tools.main import current_time

    now = current_time.invoke({})
    print(f"Current time: {now}")
"""

from datetime import datetime

from langchain_core.tools import tool


@tool
def current_time() -> str:
    """
    Return the current local date and time in ISO format.

    :return: Current date and time formatted as ISO string (seconds precision).
    :rtype: str

    **Usage example**::

        from tools.main import current_time

        time_str = current_time.invoke({})
        print(time_str)
    """
    return datetime.now().isoformat(timespec="seconds")
