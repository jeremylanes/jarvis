"""
Composition-based offline Voice Engine (STT + TTS) and Hologram callback module.

Provides a minimal, thread-safe voice pipeline built on Vosk (streaming speech
detection), optional CPU Whisper (high-accuracy refinement), Piper ONNX
(pipelined low-latency speech synthesis), and sounddevice audio I/O. Includes
instant barge-in interruption, acoustic model path fallback, wake-word gating,
and a LangChain callback that synchronizes tool execution with the hologram HUD
without any hardcoded spoken persona phrases.

**Usage example**::

    from jarvis.voice import VoiceEngine

    engine = VoiceEngine.create(wake_word_enabled=False)
    utterance = engine.listen()
    completed = engine.speak(utterance, prefix="JARVIS: ")
"""

import io
import json
import logging
import queue
import re
import select
import shutil
import sys
import termios
import threading
import time
import unicodedata
import warnings
import wave
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
import whisper
from langchain_core.callbacks import BaseCallbackHandler
from piper.voice import PiperVoice
from vosk import KaldiRecognizer, Model, SetLogLevel

SetLogLevel(-1)

warnings.filterwarnings("ignore", message="Performing inference on CPU when CUDA is available")
warnings.filterwarnings("ignore", category=UserWarning, module="whisper")

logger = logging.getLogger(__name__)

SRC_ROOT = Path(__file__).resolve().parent.parent
VOSK_MODEL_REL = Path("vosk-model-small-fr-0.22")
PIPER_MODEL_REL = Path("piper") / "fr_FR-upmc-medium.onnx"
DEFAULT_WAKE_WORDS: tuple[str, ...] = ("jarvis", "hey jarvis", "ok jarvis", "dis jarvis")
WHISPER_MODEL_NAME = "medium"
WHISPER_DEVICE = "cpu"

_whisper_model_cache: dict[tuple[str, str], whisper.Whisper] = {}


def resolve_model_path(relative_path: str | Path, src_root: Path | None = None) -> Path:
    """Resolve an acoustic model path from ``jarvis/model`` with legacy fallback.

    Checks ``<src_root>/jarvis/model/<relative_path>`` first and falls back to
    ``<src_root>/speech2text2speech/model/<relative_path>`` so existing model
    binaries work seamlessly without duplicating large weights.

    :param relative_path: Model path relative to the ``model/`` directory.
    :type relative_path: str | pathlib.Path
    :param src_root: Optional root directory containing package folders (defaults to ``src``).
    :type src_root: pathlib.Path | None
    :return: Resolved filesystem path to the existing model file or directory.
    :rtype: pathlib.Path
    :raises FileNotFoundError: If the model does not exist in either candidate directory.

    **Usage example**::

        vosk_dir = resolve_model_path("vosk-model-small-fr-0.22")
    """
    root = src_root if src_root is not None else SRC_ROOT
    rel = Path(relative_path)
    candidates = [
        root / "jarvis" / "model" / rel,
        root / "speech2text2speech" / "model" / rel,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    searched = ", ".join(str(path) for path in candidates)
    raise FileNotFoundError(f"Acoustic model '{rel}' not found. Searched: {searched}")


def load_whisper_model(
    model_name: str = WHISPER_MODEL_NAME,
    device: str = WHISPER_DEVICE,
) -> whisper.Whisper | None:
    """Load and cache a Whisper speech recognition model, defaulting strictly to CPU.

    Running Whisper on CPU preserves dedicated GPU VRAM for local LLM inference.

    :param model_name: Whisper model size identifier (e.g. ``"medium"`` or ``"small"``).
    :type model_name: str
    :param device: Target compute device (defaults to ``"cpu"``).
    :type device: str
    :return: Cached Whisper model instance, or ``None`` if loading fails.
    :rtype: whisper.Whisper | None

    **Usage example**::

        model = load_whisper_model("medium", device="cpu")
    """
    key = (model_name, device)
    if key in _whisper_model_cache:
        return _whisper_model_cache[key]

    try:
        logger.info("Loading Whisper model (%s) on %s...", model_name, device)
        model = whisper.load_model(model_name, device=device)
        _whisper_model_cache[key] = model
        logger.info("Whisper model loaded on %s.", device)
        return model
    except Exception as exc:
        logger.error("Failed to load Whisper model '%s' on %s: %s", model_name, device, exc)
        return None


def _normalize_for_wake(text: str) -> str:
    """Strip diacritics and lowercase text for accent-insensitive wake matching.

    :param text: Input text to normalize.
    :type text: str
    :return: Accent-free lowercase string.
    :rtype: str

    **Usage example**::

        normalized = _normalize_for_wake("Hey Jarvis")
    """
    nfd = unicodedata.normalize("NFD", text.lower())
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def extract_wake_command(text: str, wake_words: Sequence[str]) -> tuple[bool, str]:
    """Detect a wake phrase in text and return any trailing command.

    Performs accent-insensitive, case-insensitive, longest-first word-boundary
    matching and trims leading punctuation from the extracted trailing command.

    :param text: Raw transcribed user utterance.
    :type text: str
    :param wake_words: Sequence of accepted wake phrases.
    :type wake_words: collections.abc.Sequence[str]
    :return: Tuple ``(matched, command)`` where ``command`` is empty when only
        the wake word was spoken.
    :rtype: tuple[bool, str]

    **Usage example**::

        matched, cmd = extract_wake_command("Hey Jarvis, check status", ["jarvis", "hey jarvis"])
    """
    if not text or not text.strip():
        return False, ""

    cleaned_phrases = sorted(
        {_normalize_for_wake(word).strip() for word in wake_words if word and word.strip()},
        key=len,
        reverse=True,
    )
    if not cleaned_phrases:
        return False, ""

    orig_indices: list[int] = []
    norm_chars: list[str] = []
    for idx, ch in enumerate(text):
        for sub in unicodedata.normalize("NFD", ch.lower()):
            if unicodedata.category(sub) != "Mn":
                norm_chars.append(sub)
                orig_indices.append(idx)
    norm_text = "".join(norm_chars)

    for phrase in cleaned_phrases:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")
        match = pattern.search(norm_text)
        if match:
            end_norm = match.end()
            remainder = "" if end_norm >= len(orig_indices) else text[orig_indices[end_norm]:]
            remainder = re.sub(r"^[\s,:;!?.\-]+", "", remainder).strip()
            return True, remainder

    return False, ""


def split_sentences(text: str) -> list[str]:
    """Split text into natural sentences for pipelined TTS, merging tiny fragments.

    Fragments shorter than 24 characters are merged with adjacent chunks to
    prevent choppy audio transitions during pipelined synthesis.

    :param text: Cleaned conversational text to split.
    :type text: str
    :return: Ordered list of non-empty sentence chunks.
    :rtype: list[str]

    **Usage example**::

        chunks = split_sentences("Ready. All diagnostics have completed cleanly.")
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    parts = re.split(r"(?<=[.!?])\s+", cleaned)
    chunks: list[str] = []
    for part in parts:
        piece = part.strip()
        if not piece:
            continue
        if chunks and (len(chunks[-1]) < 24 or len(piece) < 24):
            chunks[-1] = f"{chunks[-1]} {piece}"
        else:
            chunks.append(piece)
    return chunks


def _strip_markdown(text: str) -> str:
    """Remove residual reasoning tags and markdown syntax prior to TTS synthesis.

    :param text: Raw assistant response text.
    :type text: str
    :return: Plain spoken-ready text with normalized spacing.
    :rtype: str

    **Usage example**::

        plain = _strip_markdown("**System ready.** See [docs](https://example.com).")
    """
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    cleaned = re.sub(r"```[\s\S]*?```", "", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"\*{1,3}([^\*]+)\*{1,3}", r"\1", cleaned)
    cleaned = re.sub(r"(?<!\w)_{1,3}([^_]+)_{1,3}(?!\w)", r"\1", cleaned)
    cleaned = cleaned.replace("*", "")
    cleaned = re.sub(r"^\s*#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*[-+]\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"\n+", " ", cleaned)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _truncate_line(text: str, prefix: str = "", margin: int = 2) -> str:
    """Truncate text from the left to fit cleanly on a single terminal line.

    :param text: Live transcription text to display.
    :type text: str
    :param prefix: Line prefix prepended before the text.
    :type prefix: str
    :param margin: Safety margin subtracted from terminal columns.
    :type margin: int
    :return: Single-line fitted text.
    :rtype: str

    **Usage example**::

        fitted = _truncate_line("Long streaming utterance text", prefix="You: ")
    """
    cols = shutil.get_terminal_size((80, 24)).columns
    max_len = max(10, cols - len(prefix) - margin)
    if len(text) > max_len:
        return "..." + text[-(max_len - 3):]
    return text


@contextmanager
def _suppress_terminal_echo() -> Iterator[None]:
    """Disable interactive TTY input echo during streaming TTS playback.

    Restores terminal attributes unconditionally on exit and acts as a no-op
    when stdin is not attached to a TTY.

    :return: Context manager iterator.
    :rtype: collections.abc.Iterator[None]

    **Usage example**::

        with _suppress_terminal_echo():
            print("Streaming response...")
    """
    if not sys.stdin.isatty():
        yield
        return

    fd = sys.stdin.fileno()
    old_attrs = None
    try:
        old_attrs = termios.tcgetattr(fd)
        new_attrs = list(old_attrs)
        new_attrs[3] = new_attrs[3] & ~termios.ECHO
        termios.tcsetattr(fd, termios.TCSANOW, new_attrs)
    except (termios.error, OSError, ValueError) as exc:
        logger.debug("Unable to disable TTY echo: %s", exc)
        old_attrs = None

    try:
        yield
    finally:
        if old_attrs is not None:
            try:
                termios.tcsetattr(fd, termios.TCSANOW, old_attrs)
            except (termios.error, OSError, ValueError) as exc:
                logger.debug("Unable to restore TTY echo: %s", exc)


def _set_hologram_state(hologram: object | None, state: str) -> None:
    """Safely update a hologram controller's visual state.

    Prefers ``set_state(state)`` and falls back to ``set_speaking(bool)`` when
    integrating with simplified stubs.

    :param hologram: Optional hologram controller instance.
    :type hologram: object | None
    :param state: Target hologram state name.
    :type state: str

    **Usage example**::

        _set_hologram_state(hologram, "thinking")
    """
    if hologram is None:
        return
    if hasattr(hologram, "set_state"):
        try:
            hologram.set_state(state)
        except Exception as exc:
            logger.debug("Failed to set hologram state '%s': %s", state, exc)
    elif hasattr(hologram, "set_speaking"):
        try:
            hologram.set_speaking(state == "speaking")
        except Exception as exc:
            logger.debug("Failed to set hologram speaking state: %s", exc)


class HologramToolCallback(BaseCallbackHandler):
    """LangChain callback handler synchronizing tool execution with the hologram HUD.

    Transitions the hologram to ``"thinking"`` whenever a tool starts and tracks
    invoked tool names without emitting any hardcoded spoken TTS sentences.

    :param hologram: Optional hologram controller exposing ``set_state(state)``.
    :type hologram: object | None

    **Usage example**::

        cb = HologramToolCallback(hologram=None)
        cb.on_tool_start({"name": "web_search"}, {"query": "news"})
        cb.reset()
    """

    def __init__(self, hologram: object | None = None, show_progress: bool = False) -> None:
        """Initialize the callback handler with an optional hologram reference.

        :param hologram: Optional hologram controller instance.
        :type hologram: object | None
        :param show_progress: Print live non-spoken tool telemetry lines to stdout.
        :type show_progress: bool

        **Usage example**::

            cb = HologramToolCallback(show_progress=True)
        """
        super().__init__()
        self.hologram = hologram
        self.show_progress = show_progress
        self.invoked_tools: list[str] = []

    def reset(self) -> None:
        """Clear the list of invoked tools between conversation turns.

        **Usage example**::

            cb = HologramToolCallback()
            cb.reset()
        """
        self.invoked_tools.clear()

    def on_tool_start(self, serialized: dict, input_str: str | dict, **kwargs) -> None:
        """Transition hologram to ``"thinking"`` and record the invoked tool name.

        :param serialized: Tool serialization metadata containing ``name`` or ``id``.
        :type serialized: dict
        :param input_str: Input payload forwarded to the tool.
        :type input_str: str | dict

        **Usage example**::

            cb = HologramToolCallback()
            cb.on_tool_start({"name": "calculator"}, "2 + 2")
        """
        _set_hologram_state(self.hologram, "thinking")
        tool_name = str(serialized.get("name") or serialized.get("id") or "").strip()
        if tool_name:
            self.invoked_tools.append(tool_name)
            logger.info("Executing tool: %s", tool_name)
            if self.show_progress:
                print(f"  [tool] {tool_name}...", flush=True)


@dataclass
class VoiceEngine:
    """Composition-based offline voice engine unifying STT, TTS, and HUD sync.

    Combines Vosk streaming speech detection, optional CPU Whisper refinement,
    sentence-pipelined Piper TTS synthesis, real-time RMS hologram animation,
    clean barge-in interruption, and optional wake-word gating.

    :param vosk_model: Optional pre-loaded Vosk acoustic model.
    :type vosk_model: vosk.Model | None
    :param recognizer: Optional pre-loaded Vosk Kaldi recognizer.
    :type recognizer: vosk.KaldiRecognizer | None
    :param whisper_model: Optional CPU Whisper model for utterance refinement.
    :type whisper_model: object | None
    :param voice: Optional pre-loaded Piper ONNX voice instance.
    :type voice: piper.voice.PiperVoice | None
    :param hologram: Optional hologram HUD controller.
    :type hologram: object | None
    :param wake_word_enabled: Whether wake-word gating is active.
    :type wake_word_enabled: bool
    :param wake_words: Accepted wake phrases when wake-word gating is enabled.
    :type wake_words: list[str]
    :param active_window_seconds: Grace window duration in seconds after waking.
    :type active_window_seconds: float
    :param min_speech_rms: Minimum normalized chunk RMS energy required by VAD.
    :type min_speech_rms: float
    :param post_tts_cooldown: Delay in seconds after TTS before opening microphone.
    :type post_tts_cooldown: float
    :param on_wake: Optional callback invoked when only a wake word is spoken.
    :type on_wake: collections.abc.Callable[[], None] | None

    **Usage example**::

        engine = VoiceEngine.create(wake_word_enabled=False)
        user_text = engine.listen()
        engine.speak(user_text, prefix="JARVIS: ")
    """

    vosk_model: Model | None = None
    recognizer: KaldiRecognizer | None = None
    whisper_model: object | None = None
    voice: PiperVoice | None = None
    hologram: object | None = None
    wake_word_enabled: bool = False
    wake_words: list[str] = field(default_factory=lambda: list(DEFAULT_WAKE_WORDS))
    active_window_seconds: float = 30.0
    min_speech_rms: float = 0.015
    post_tts_cooldown: float = 0.35
    on_wake: Callable[[], None] | None = None

    _audio_queue: queue.Queue = field(default_factory=queue.Queue, init=False)
    _speak_lock: threading.RLock = field(default_factory=threading.RLock, init=False)
    _interrupt_speak: bool = field(default=False, init=False)
    _is_speaking: bool = field(default=False, init=False)
    _active_until: float = field(default=0.0, init=False)
    _last_speak_end: float = field(default=0.0, init=False)

    @classmethod
    def create(
        cls,
        hologram: object | None = None,
        whisper_model_name: str = WHISPER_MODEL_NAME,
        whisper_device: str = WHISPER_DEVICE,
        wake_word_enabled: bool = False,
        wake_words: Sequence[str] | None = None,
        active_window_seconds: float = 30.0,
    ) -> "VoiceEngine":
        """Create a fully initialized :class:`VoiceEngine` with resolved acoustic models.

        :param hologram: Optional hologram HUD controller.
        :type hologram: object | None
        :param whisper_model_name: Whisper model size (pass empty string to disable).
        :type whisper_model_name: str
        :param whisper_device: Compute device for Whisper (defaults to ``"cpu"``).
        :type whisper_device: str
        :param wake_word_enabled: Enable wake-word gating on startup.
        :type wake_word_enabled: bool
        :param wake_words: Optional custom sequence of wake phrases.
        :type wake_words: collections.abc.Sequence[str] | None
        :param active_window_seconds: Grace window duration in seconds after waking.
        :type active_window_seconds: float
        :return: Ready-to-use :class:`VoiceEngine` instance.
        :rtype: VoiceEngine

        **Usage example**::

            engine = VoiceEngine.create(hologram=None, whisper_model_name="medium")
        """
        whisper_model = (
            load_whisper_model(whisper_model_name, device=whisper_device)
            if whisper_model_name
            else None
        )
        vosk_path = resolve_model_path(VOSK_MODEL_REL)
        piper_path = resolve_model_path(PIPER_MODEL_REL)

        vosk_model = Model(str(vosk_path))
        recognizer = KaldiRecognizer(vosk_model, 16000)
        piper_voice = PiperVoice.load(str(piper_path))

        return cls(
            vosk_model=vosk_model,
            recognizer=recognizer,
            whisper_model=whisper_model,
            voice=piper_voice,
            hologram=hologram,
            wake_word_enabled=wake_word_enabled,
            wake_words=list(wake_words) if wake_words is not None else list(DEFAULT_WAKE_WORDS),
            active_window_seconds=active_window_seconds,
        )

    def _ensure_recognizer(self) -> KaldiRecognizer:
        """Lazily initialize the Vosk model and 16 kHz recognizer when not injected.

        :return: Active KaldiRecognizer instance.
        :rtype: vosk.KaldiRecognizer

        **Usage example**::

            rec = engine._ensure_recognizer()
        """
        if self.recognizer is None:
            if self.vosk_model is None:
                vosk_path = resolve_model_path(VOSK_MODEL_REL)
                self.vosk_model = Model(str(vosk_path))
            self.recognizer = KaldiRecognizer(self.vosk_model, 16000)
        return self.recognizer

    def _ensure_voice(self) -> PiperVoice:
        """Lazily load the Piper ONNX voice model when not injected.

        :return: Active PiperVoice instance.
        :rtype: piper.voice.PiperVoice

        **Usage example**::

            voice = engine._ensure_voice()
        """
        if self.voice is None:
            piper_path = resolve_model_path(PIPER_MODEL_REL)
            self.voice = PiperVoice.load(str(piper_path))
        return self.voice

    def _audio_callback(self, indata, frames, time_info, status) -> None:
        """Enqueue incoming microphone PCM frames from sounddevice.

        :param indata: Raw PCM byte buffer captured by PortAudio.
        :type indata: object
        :param frames: Frame count in the buffer.
        :type frames: int
        :param time_info: PortAudio timing metadata.
        :type time_info: object
        :param status: Stream warning/error status flags.
        :type status: object

        **Usage example**::

            stream = sd.RawInputStream(callback=engine._audio_callback)
        """
        if status:
            logger.warning("Audio input stream status: %s", status)
        if self._is_speaking or (time.monotonic() - self._last_speak_end) < self.post_tts_cooldown:
            return
        self._audio_queue.put(bytes(indata))

    def _synthesize_sentence(self, sentence: str) -> tuple[np.ndarray, int]:
        """Synthesize a single sentence to float32 PCM samples using Piper.

        :param sentence: Plain text sentence to synthesize.
        :type sentence: str
        :return: Tuple ``(samples, sample_rate)``.
        :rtype: tuple[numpy.ndarray, int]

        **Usage example**::

            samples, sr = engine._synthesize_sentence("Diagnostics complete.")
        """
        voice = self._ensure_voice()
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wav_file:
            voice.synthesize_wav(sentence, wav_file)
        buf.seek(0)
        return sf.read(buf, dtype="float32")

    def _transcribe_with_whisper(self, chunks: list[bytes]) -> str:
        """Refine recorded PCM audio chunks with the optional CPU Whisper model.

        :param chunks: Recorded raw int16 PCM byte chunks.
        :type chunks: list[bytes]
        :return: Stripped Whisper transcript, or empty string on fallback.
        :rtype: str

        **Usage example**::

            refined = engine._transcribe_with_whisper(recorded_chunks)
        """
        if self.whisper_model is None or not chunks:
            return ""
        try:
            audio_int16 = np.frombuffer(b"".join(chunks), dtype=np.int16)
            if audio_int16.size == 0:
                return ""
            audio_float = audio_int16.astype(np.float32) / 32768.0
            result = self.whisper_model.transcribe(
                audio_float,
                language="fr",
                fp16=False,
                task="transcribe",
                condition_on_previous_text=False,
                temperature=0.0,
            )
            return (result.get("text") or "").strip()
        except Exception as exc:
            logger.warning("Whisper refinement failed, falling back to Vosk: %s", exc)
            return ""

    def refresh_active_window(self) -> None:
        """Extend the active wake-word grace window from the current monotonic clock.

        **Usage example**::

            engine = VoiceEngine(wake_word_enabled=True)
            engine.refresh_active_window()
        """
        self._active_until = time.monotonic() + max(0.0, self.active_window_seconds)

    def set_wake_word_enabled(self, enabled: bool) -> None:
        """Enable or disable wake-word gating dynamically.

        :param enabled: True to enforce wake-word gating, False to listen continuously.
        :type enabled: bool

        **Usage example**::

            engine = VoiceEngine()
            engine.set_wake_word_enabled(True)
        """
        self.wake_word_enabled = bool(enabled)
        if not self.wake_word_enabled:
            self._active_until = 0.0

    def interrupt(self) -> None:
        """Immediately halt ongoing speech playback and signal synthesis to stop.

        **Usage example**::

            engine = VoiceEngine()
            engine.interrupt()
        """
        self._interrupt_speak = True
        try:
            sd.stop()
        except Exception as exc:
            logger.debug("Error stopping sounddevice playback: %s", exc)

    def _drain_queue(self, target_queue: queue.Queue) -> None:
        """Discard any pending items in a queue without blocking.

        :param target_queue: Queue to drain.
        :type target_queue: queue.Queue

        **Usage example**::

            engine._drain_queue(engine._audio_queue)
        """
        while not target_queue.empty():
            try:
                target_queue.get_nowait()
            except queue.Empty:
                break

    def speak(self, text: str, prefix: str = "") -> bool:
        """Synthesize and play text with sentence pipelining and clean barge-in support.

        Strips residual markdown, pre-synthesizes upcoming sentences in a background
        thread, pushes 40 FPS audio RMS amplitude to the hologram HUD, suppresses
        TTY echo, and catches ``KeyboardInterrupt`` for instant barge-in without
        crashing the caller.

        :param text: Text to synthesize and speak.
        :type text: str
        :param prefix: Optional terminal prefix printed before streaming words.
        :type prefix: str
        :return: ``True`` if speech finished normally, ``False`` if interrupted.
        :rtype: bool

        **Usage example**::

            completed = engine.speak("All systems nominal.", prefix="JARVIS: ")
        """
        if not text or not text.strip():
            return True

        clean_text = _strip_markdown(text)
        if not clean_text:
            return True

        with self._speak_lock:
            self._interrupt_speak = False
            self._is_speaking = True
            sentences = split_sentences(clean_text)
            if not sentences:
                self._is_speaking = False
                _set_hologram_state(self.hologram, "idle")
                return True

            audio_queue: queue.Queue[
                tuple[str, np.ndarray | None, int, Exception | None] | None
            ] = queue.Queue(maxsize=2)

            def _put_item(
                item: tuple[str, np.ndarray | None, int, Exception | None] | None,
            ) -> bool:
                """Enqueue a synthesized item while remaining responsive to interrupts.

                :param item: Synthesized payload tuple or ``None`` sentinel.
                :type item: tuple[str, numpy.ndarray | None, int, Exception | None] | None
                :return: True if enqueued, False if aborted due to interruption.
                :rtype: bool

                **Usage example**::

                    # Called internally by the synthesis producer thread
                    pass
                """
                while not self._interrupt_speak:
                    try:
                        audio_queue.put(item, timeout=0.05)
                        return True
                    except queue.Full:
                        continue
                return False

            def _producer() -> None:
                """Pre-synthesize upcoming sentences ahead of audio playback.

                **Usage example**::

                    # Started internally as a daemon thread by speak()
                    pass
                """
                for sentence in sentences:
                    if self._interrupt_speak:
                        break
                    try:
                        samples, sample_rate = self._synthesize_sentence(sentence)
                        if not _put_item((sentence, samples, sample_rate, None)):
                            break
                    except Exception as exc:
                        if not _put_item((sentence, None, 0, exc)):
                            break
                _put_item(None)

            producer_thread = threading.Thread(target=_producer, daemon=True)
            producer_thread.start()

            _set_hologram_state(self.hologram, "speaking")
            fps = 40
            interrupted = False

            with _suppress_terminal_echo():
                if prefix:
                    print(prefix, end="", flush=True)

                try:
                    while True:
                        if self._interrupt_speak:
                            interrupted = True
                            break

                        try:
                            item = audio_queue.get(timeout=0.05)
                        except queue.Empty:
                            if self._interrupt_speak:
                                interrupted = True
                                break
                            if not producer_thread.is_alive():
                                break
                            continue
                        if item is None:
                            break
                        if self._interrupt_speak:
                            interrupted = True
                            break

                        sentence, data, sr, synth_err = item
                        if synth_err is not None or data is None or sr <= 0:
                            logger.error("TTS synthesis error: %s", synth_err)
                            print(f"{sentence} ", end="", flush=True)
                            continue

                        words = sentence.split()
                        if not words:
                            continue

                        duration = len(data) / sr
                        weights = [len(w) + 1 for w in words]
                        total_weight = sum(weights) or 1
                        word_delays = [duration * w / total_weight for w in weights]

                        sd.play(data, sr)
                        frame_samples = max(1, int(sr / fps))
                        current_sample = 0

                        for idx, word in enumerate(words):
                            if self._interrupt_speak:
                                interrupted = True
                                break

                            print(f"{word} ", end="", flush=True)
                            t_end = time.monotonic() + word_delays[idx]

                            while time.monotonic() < t_end and not self._interrupt_speak:
                                chunk = data[current_sample:current_sample + frame_samples]
                                if (
                                    len(chunk) > 0
                                    and self.hologram is not None
                                    and hasattr(self.hologram, "push_amplitude")
                                ):
                                    rms = float(np.sqrt(np.mean(chunk ** 2)))
                                    self.hologram.push_amplitude(min(1.0, rms / 0.12))
                                current_sample += frame_samples
                                time.sleep(1.0 / fps)

                        if self._interrupt_speak:
                            interrupted = True
                            break

                        while not self._interrupt_speak:
                            stream = sd.get_stream()
                            if not stream or not stream.active:
                                break
                            time.sleep(0.015)

                except KeyboardInterrupt:
                    interrupted = True
                    self.interrupt()
                except Exception as exc:
                    logger.error("Audio playback error: %s", exc)
                finally:
                    self._interrupt_speak = True
                    self._drain_queue(audio_queue)
                    try:
                        sd.stop()
                    except Exception as exc:
                        logger.debug("Error stopping sounddevice in finally: %s", exc)
                    producer_thread.join(timeout=1.0)
                    self._last_speak_end = time.monotonic()
                    self._is_speaking = False
                    if self.hologram is not None and hasattr(self.hologram, "push_amplitude"):
                        try:
                            self.hologram.push_amplitude(0.0)
                        except Exception as exc:
                            logger.debug("Failed to reset hologram amplitude: %s", exc)
                    _set_hologram_state(self.hologram, "idle")
                    print()

            return not interrupted

    def listen(self, timeout_silence: float = 1.2, allow_keyboard: bool = True) -> str:
        """Capture a single conversational turn via microphone or keyboard input.

        Enforces post-TTS cooldown, applies an RMS voice-activity gate, supports
        non-blocking keyboard input that bypasses wake-word gating, optionally
        refines audio via CPU Whisper, and invokes :attr:`on_wake` when only a
        wake phrase is detected.

        :param timeout_silence: Silence duration in seconds indicating end of turn.
        :type timeout_silence: float
        :param allow_keyboard: Whether non-blocking stdin keyboard input is accepted.
        :type allow_keyboard: bool
        :return: Final transcribed or typed user utterance, or ``"exit"`` on interrupt.
        :rtype: str

        **Usage example**::

            turn = engine.listen(timeout_silence=1.2, allow_keyboard=True)
        """
        cooldown_left = (self._last_speak_end + self.post_tts_cooldown) - time.monotonic()
        if cooldown_left > 0.0:
            time.sleep(cooldown_left)

        recognizer = self._ensure_recognizer()
        self._drain_queue(self._audio_queue)
        recognizer.Reset()

        print("\nYou (speak or type): ", end="", flush=True)

        speech_started = False
        accumulated_chunks: list[str] = []
        recorded_audio: list[bytes] = []
        pre_speech_buffer: deque[bytes] = deque(maxlen=3)
        last_speech_time = time.monotonic()
        peak_rms = 0.0

        def _reset_turn_buffers() -> None:
            """Reset per-utterance speech accumulation buffers.

            **Usage example**::

                # Called internally when discarding noise or standby speech
                pass
            """
            nonlocal speech_started, peak_rms, accumulated_chunks, recorded_audio
            speech_started = False
            peak_rms = 0.0
            accumulated_chunks = []
            recorded_audio = []
            pre_speech_buffer.clear()

        try:
            with sd.RawInputStream(
                samplerate=16000,
                blocksize=4000,
                dtype="int16",
                channels=1,
                callback=self._audio_callback,
            ):
                while True:
                    if allow_keyboard:
                        rlist, _, _ = select.select([sys.stdin], [], [], 0.03)
                        if rlist:
                            line = sys.stdin.readline()
                            if line == "":
                                allow_keyboard = False
                            else:
                                typed = line.strip()
                                if typed:
                                    _set_hologram_state(self.hologram, "idle")
                                    self.refresh_active_window()
                                    return typed
                                print("\rYou (speak or type): ", end="", flush=True)

                    while not self._audio_queue.empty():
                        data = self._audio_queue.get_nowait()
                        samples = np.frombuffer(data, dtype=np.int16)
                        chunk_rms = (
                            float(np.sqrt(np.mean((samples.astype(np.float32) / 32768.0) ** 2)))
                            if samples.size > 0
                            else 0.0
                        )
                        if not speech_started:
                            pre_speech_buffer.append(data)
                            if chunk_rms < self.min_speech_rms:
                                continue
                            peak_rms = max(peak_rms, chunk_rms)
                        else:
                            recorded_audio.append(data)
                            peak_rms = max(peak_rms, chunk_rms)

                        if recognizer.AcceptWaveform(data):
                            res = json.loads(recognizer.Result())
                            chunk_text = res.get("text", "").strip()
                            if chunk_text:
                                if not speech_started:
                                    speech_started = True
                                    recorded_audio = list(pre_speech_buffer)
                                    _set_hologram_state(self.hologram, "listening")
                                last_speech_time = time.monotonic()
                                accumulated_chunks.append(chunk_text)
                                disp = _truncate_line(" ".join(accumulated_chunks), prefix="You: ")
                                print(f"\rYou: {disp} \033[K", end="", flush=True)
                        else:
                            partial = json.loads(recognizer.PartialResult()).get("partial", "").strip()
                            if partial:
                                if not speech_started:
                                    speech_started = True
                                    recorded_audio = list(pre_speech_buffer)
                                    _set_hologram_state(self.hologram, "listening")
                                last_speech_time = time.monotonic()
                                disp = _truncate_line(
                                    " ".join(accumulated_chunks + [partial]),
                                    prefix="You: ",
                                )
                                print(f"\rYou: {disp} \033[K", end="", flush=True)

                    if speech_started and (time.monotonic() - last_speech_time >= timeout_silence):
                        final_extra = json.loads(recognizer.FinalResult()).get("text", "").strip()
                        if final_extra:
                            accumulated_chunks.append(final_extra)

                        full_utterance = " ".join(accumulated_chunks).strip()
                        refined = self._transcribe_with_whisper(recorded_audio)
                        if refined:
                            full_utterance = refined

                        if full_utterance and peak_rms >= self.min_speech_rms:
                            if self.wake_word_enabled and time.monotonic() > self._active_until:
                                matched, command = extract_wake_command(full_utterance, self.wake_words)
                                if not matched:
                                    _set_hologram_state(self.hologram, "idle")
                                    _reset_turn_buffers()
                                    print(
                                        "\r\033[KYou (standby - say wake word or type): ",
                                        end="",
                                        flush=True,
                                    )
                                    continue

                                self.refresh_active_window()
                                if not command:
                                    print(f"\r\033[KYou: {full_utterance}")
                                    before_wake = self._last_speak_end
                                    if self.on_wake is not None:
                                        self.on_wake()
                                    if self._last_speak_end > before_wake:
                                        cooldown_rem = (
                                            self._last_speak_end + self.post_tts_cooldown
                                        ) - time.monotonic()
                                        if cooldown_rem > 0.0:
                                            time.sleep(cooldown_rem)
                                        self._drain_queue(self._audio_queue)
                                    recognizer.Reset()
                                    _reset_turn_buffers()
                                    print("\nYou (speak or type): ", end="", flush=True)
                                    continue
                                full_utterance = command
                            else:
                                self.refresh_active_window()

                            print(f"\r\033[KYou: {full_utterance}")
                            return full_utterance

                        _set_hologram_state(self.hologram, "idle")
                        _reset_turn_buffers()
                        print("\r\033[KYou (speak or type): ", end="", flush=True)

                    time.sleep(0.01)

        except KeyboardInterrupt:
            _set_hologram_state(self.hologram, "idle")
            print("\nInput interrupted.")
            raise
        except Exception as exc:
            _set_hologram_state(self.hologram, "idle")
            logger.error("Audio capture error: %s", exc)
            return input().strip()
