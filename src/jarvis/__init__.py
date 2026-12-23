"""J.A.R.V.I.S. unified personal operating system package.

Re-exports the public core, toolkit, voice, HUD, and application APIs.

**Usage example**::

    from jarvis import JarvisConfig, JarvisOS

    cfg = JarvisConfig(text_only=True, enable_hud=False)
    app = JarvisOS(cfg)
"""

from jarvis.app import JarvisOS, main
from jarvis.brain import JarvisBrain, LLMProviderError, ModelManager, clean_response
from jarvis.config import VALID_PROVIDERS, JarvisConfig
from jarvis.hologram import JarvisHologram
from jarvis.memory import ConversationHistory, MemoryFact, MemoryStore
from jarvis.scheduler import JarvisScheduler, ScheduledItem, SystemWatchdog, WatchdogThresholds
from jarvis.tools import create_jarvis_tools
from jarvis.voice import HologramToolCallback, VoiceEngine

__all__ = [
    "ConversationHistory",
    "HologramToolCallback",
    "JarvisBrain",
    "JarvisConfig",
    "JarvisHologram",
    "JarvisOS",
    "JarvisScheduler",
    "LLMProviderError",
    "MemoryFact",
    "MemoryStore",
    "ModelManager",
    "ScheduledItem",
    "SystemWatchdog",
    "VALID_PROVIDERS",
    "VoiceEngine",
    "WatchdogThresholds",
    "clean_response",
    "create_jarvis_tools",
    "main",
]
