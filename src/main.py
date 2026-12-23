"""Thin CLI entrypoint launching :mod:`jarvis.app`.

Keeps ``python3 src/main.py`` and ``./bin/run`` clean by delegating directly to
:func:`jarvis.app.main`.

**Usage example**::

    python3 src/main.py --text-only --no-hud
"""

from __future__ import annotations

from jarvis.app import JarvisOS, main
from jarvis.brain import clean_response

__all__ = ["JarvisOS", "clean_response", "main"]


if __name__ == "__main__":
    raise SystemExit(main())
