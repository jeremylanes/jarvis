"""
Speech-to-Text and Text-to-Speech package.

Provides unified offline speech recognition (Vosk + Whisper), offline speech
synthesis (Piper) integrated with holographic HUD visualizers, and real-time
verbal action callbacks for LangChain agents.

**Usage example**::

    from speech2text2speech import SpeechToTextToSpeech, JarvisHologram, JarvisActionVoiceCallback

    voice_engine = SpeechToTextToSpeech.create()
"""

from speech2text2speech.hologram import JarvisHologram, attach_to_tts
from speech2text2speech.main import (
    JarvisActionVoiceCallback,
    SpeechToText,
    SpeechToTextToSpeech,
    TextToSpeech,
    load_whisper_model,
    transcribe_whisper,
)

__all__ = [
    "SpeechToText",
    "TextToSpeech",
    "SpeechToTextToSpeech",
    "JarvisHologram",
    "attach_to_tts",
    "load_whisper_model",
    "transcribe_whisper",
    "JarvisActionVoiceCallback",
]
