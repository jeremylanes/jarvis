"""
Speech-to-Text and Text-to-Speech pipeline module.

This module provides three dataclass-based components for building a local,
offline voice assistant pipeline:

- :class:`SpeechToText` – captures microphone input, streams live transcription with Vosk
  and supports both single-turn capture and continuous paragraph logging.
- :class:`TextToSpeech` – synthesises speech from text with Piper, plays audio through sounddevice,
  streams words synchronously to the terminal, and pulses holographic amplitude in real time.
- :class:`SpeechToTextToSpeech` – a convenience class that composes both capabilities through
  multiple inheritance.

All speech recognition is performed offline using a Vosk model stored under
``model/vosk-model-small-fr-0.22/`` relative to this file. TTS synthesis
relies on a Piper ONNX model stored under
``model/piper/fr_FR-upmc-medium.onnx``.

**Usage example**::

    # Text-to-speech only
    from speech2text2speech.main import TextToSpeech

    tts = TextToSpeech()
    tts.speak("Bonjour Monsieur.")

    # Live conversational turn capture
    from speech2text2speech.main import SpeechToText

    stt = SpeechToText()
    user_input = stt.listen_user_turn()
    print(f"Captured: {user_input}")

    # Combined pipeline
    from speech2text2speech.main import SpeechToTextToSpeech

    agent = SpeechToTextToSpeech()
    agent.speak("Système prêt.")
"""

import io
import json
import logging
import queue
import re
import select
import shutil
import sys
import threading
import time
import warnings
import wave
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar

import numpy as np
import sounddevice as sd
import soundfile as sf
import whisper
from langchain_core.callbacks import BaseCallbackHandler
from piper.voice import PiperVoice
from vosk import KaldiRecognizer, Model

warnings.filterwarnings("ignore", message="Performing inference on CPU when CUDA is available")
warnings.filterwarnings("ignore", category=UserWarning, module="whisper")

logger = logging.getLogger(__name__)

# Robust path resolution
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model/vosk-model-small-fr-0.22"

# Whisper configuration (strictly CPU to preserve GPU VRAM for Ollama)
WHISPER_MODEL_NAME = "medium"
WHISPER_DEVICE = "cpu"

_whisper_model_cache: dict[tuple[str, str], whisper.Whisper] = {}


def load_whisper_model(
    model_name: str = WHISPER_MODEL_NAME, device: str = WHISPER_DEVICE
) -> whisper.Whisper | None:
    """
    Load and cache the Whisper speech recognition model explicitly on CPU.

    Running Whisper on CPU avoids consuming GPU VRAM on systems with dedicated
    graphics, reserving maximum VRAM for local LLM inference via Ollama.

    :param model_name: Whisper model size name (e.g. ``"medium"`` or ``"small"``).
    :type model_name: str
    :param device: Target device for Whisper computation (defaults to ``"cpu"``).
    :type device: str
    :return: Loaded Whisper model instance, or None if loading failed.
    :rtype: whisper.Whisper | None

    **Usage example**::

        from speech2text2speech.main import load_whisper_model

        model = load_whisper_model("medium", device="cpu")
    """
    key = (model_name, device)
    if key in _whisper_model_cache:
        return _whisper_model_cache[key]

    try:
        logger.info("Loading Whisper model (%s) on %s...", model_name, device)
        model = whisper.load_model(model_name, device=device)
        logger.info("Whisper model loaded successfully on %s.", device)
        _whisper_model_cache[key] = model
        return model
    except Exception as err:
        logger.error("Failed to load Whisper model on %s: %s", device, err)
        return None


def transcribe_whisper(model: whisper.Whisper, audio_int16: np.ndarray) -> str:
    """
    Transcribe a mono int16 audio buffer with Whisper on CPU.

    :param model: Loaded Whisper model instance.
    :type model: whisper.Whisper
    :param audio_int16: Raw PCM samples as an int16 numpy array.
    :type audio_int16: numpy.ndarray
    :return: Stripped recognized French text.
    :rtype: str

    **Usage example**::

        from speech2text2speech.main import load_whisper_model, transcribe_whisper

        model = load_whisper_model("medium", device="cpu")
        if model is not None:
            text = transcribe_whisper(model, audio_samples)
    """
    if audio_int16.size == 0:
        return ""

    audio_float = audio_int16.astype(np.float32) / 32768.0
    result = model.transcribe(
        audio_float,
        language="fr",
        fp16=False,
        task="transcribe",
        condition_on_previous_text=False,
        temperature=0.0,
    )
    return (result.get("text") or "").strip()


def _truncate_to_terminal_width(text: str, prefix: str = "", margin: int = 2) -> str:
    """
    Truncate text from the left with an ellipsis so the line fits within terminal columns.

    This prevents carriage-return (``\\r``) overwrites from overflowing and creating
    cascading wrapped lines during live streaming transcription.

    :param text: Text string to format and fit.
    :type text: str
    :param prefix: Optional prefix prepended to the line (e.g. ``"You: "``).
    :type prefix: str
    :param margin: Safety margin columns subtracted from terminal width.
    :type margin: int
    :return: Truncated text suitable for single-line live streaming display.
    :rtype: str

    **Usage example**::

        fitted = _truncate_to_terminal_width("Very long recognized text", prefix="You: ")
    """
    cols = shutil.get_terminal_size((80, 24)).columns
    max_len = max(10, cols - len(prefix) - margin)
    if len(text) > max_len:
        return "..." + text[-(max_len - 3):]
    return text


def _trim_silence(
    audio: np.ndarray, threshold: float = 0.015, pad_ms: int = 100, sr: int = 16000
) -> np.ndarray:
    """
    Trim leading and trailing silence from float32 audio samples.

    :param audio: 1D audio sample array in float32 format.
    :type audio: numpy.ndarray
    :param threshold: Amplitude threshold to distinguish speech from silence.
    :type threshold: float
    :param pad_ms: Duration in milliseconds of padding to keep around active speech.
    :type pad_ms: int
    :param sr: Audio sample rate in Hz (defaults to 16 000).
    :type sr: int
    :return: Trimmed audio array.
    :rtype: numpy.ndarray

    **Usage example**::

        trimmed = _trim_silence(audio_samples)
    """
    if audio.size == 0:
        return audio
    active = np.where(np.abs(audio) > threshold)[0]
    if len(active) == 0:
        return audio
    pad_samples = int(sr * (pad_ms / 1000.0))
    start = max(0, active[0] - pad_samples)
    end = min(len(audio), active[-1] + pad_samples)
    return audio[start:end]


@dataclass
class SpeechToText:
    """
    Offline speech-to-text transcriber backed by Vosk and optional Whisper.

    Captures raw audio from the default microphone at 16 kHz, feeds it to a
    :class:`vosk.KaldiRecognizer` for real-time live preview feedback, and optionally
    refines the complete utterance with a loaded Whisper model for high accuracy.
    Supports both conversational turn capture and continuous paragraph persistence.

    :param q: Thread-safe queue used to pass raw audio chunks from the
        sounddevice callback to the recognition loop.
    :type q: queue.Queue
    :param model: Loaded Vosk acoustic model.
    :type model: vosk.Model
    :param rec: Kaldi recogniser initialised at 16 000 Hz.
    :type rec: vosk.KaldiRecognizer
    :param accumulated_text: List of completed paragraphs collected during the
        current session.
    :type accumulated_text: list
    :param current_paragraph: Buffer for the paragraph being built from the
        most recent speech burst.
    :type current_paragraph: str
    :param last_speech_time: Unix timestamp of the last detected speech event,
        used to detect silence gaps.
    :type last_speech_time: float
    :param is_listening_msg_visible: Tracks whether the ``Listening...``
        indicator is currently printed on stdout so it can be erased cleanly.
    :type is_listening_msg_visible: bool
    :param json_path: Filesystem path where transcription paragraphs are
        persisted as a JSON array.
    :type json_path: pathlib.Path
    :param whisper_model: Optional Whisper model used for accurate final transcription.
    :type whisper_model: object | None

    **Usage example**::

        stt = SpeechToText()
        user_input = stt.listen_user_turn()
        print(f"Captured: {user_input}")
    """

    q: queue.Queue = field(default_factory=queue.Queue)
    model: Model = field(default_factory=lambda: Model(str(MODEL_PATH)))
    rec: KaldiRecognizer = field(init=False)
    accumulated_text: list = field(default_factory=list)
    current_paragraph: str = ""
    last_speech_time: float = field(default_factory=time.time)
    is_listening_msg_visible: bool = False
    json_path: Path = field(default_factory=lambda: BASE_DIR / "transcription.json")
    whisper_model: object | None = None

    def __post_init__(self):
        """
        Initialise the Kaldi recogniser after the dataclass fields are set.

        :class:`vosk.KaldiRecognizer` requires a fully loaded
        :class:`vosk.Model` instance, which is only available after
        ``__init__`` has run, hence the use of ``__post_init__``.

        Calls ``super().__post_init__()`` so that cooperative multiple
        inheritance works correctly when :class:`SpeechToTextToSpeech`
        inherits from both :class:`SpeechToText` and :class:`TextToSpeech`.
        """
        self.rec = KaldiRecognizer(self.model, 16000)
        if hasattr(super(), "__post_init__"):
            super().__post_init__()

    def callback(self, indata, frames, time_info, status):
        """
        Sounddevice stream callback that enqueues raw audio bytes.

        :param indata: Raw audio samples provided by sounddevice.
        :param frames: Number of frames in the block.
        :param time_info: Timing information from PortAudio.
        :param status: Stream status flags.

        **Usage example**::

            stream = sd.RawInputStream(callback=stt.callback, ...)
        """
        if status:
            logger.warning("Audio input stream status: %s", status)
        self.q.put(bytes(indata))

    def save_transcription(self, final: bool = False):
        """
        Flush the current paragraph buffer and persist all paragraphs to disk.

        :param final: Semantic flag indicating whether this is the end-of-session save.
        :type final: bool

        **Usage example**::

            stt = SpeechToText()
            stt.current_paragraph = "Hello world"
            stt.save_transcription()
        """
        if self.current_paragraph.strip():
            self.accumulated_text.append(self.current_paragraph.strip())
            self.current_paragraph = ""

        try:
            with open(self.json_path, "w", encoding="utf-8") as f:
                json.dump(self.accumulated_text, f, ensure_ascii=False, indent=4)
        except Exception as err:
            logger.error("Failed to save transcription: %s", err)

    def show_listening(self):
        """
        Print the ``Listening...`` indicator on stdout.

        **Usage example**::

            stt = SpeechToText()
            stt.show_listening()
        """
        print("\rListening...        ", end="\rListening...", flush=True)
        self.is_listening_msg_visible = True

    def hide_listening(self):
        """
        Erase the ``Listening...`` indicator from stdout.

        **Usage example**::

            stt = SpeechToText()
            stt.hide_listening()
        """
        if self.is_listening_msg_visible:
            print("\r" + " " * 30 + "\r", end="", flush=True)
            self.is_listening_msg_visible = False

    def listen(self, timeout_silence: float = 1.2, allow_keyboard: bool = True) -> str:
        """
        Capture a single conversational turn from the user via microphone or keyboard.

        Streams recognized speech in real time to the terminal as the user speaks.
        Returns the final transcribed utterance once end-of-speech silence is detected,
        or returns typed input immediately if the user types on the keyboard.

        :param timeout_silence: Duration of silence in seconds to detect end of speech.
        :type timeout_silence: float
        :param allow_keyboard: Whether to listen for non-blocking keyboard input.
        :type allow_keyboard: bool
        :return: Transcribed speech or typed user input.
        :rtype: str

        **Usage example**::

            stt = SpeechToText()
            text = stt.listen(timeout_silence=1.2)
            print(f"User said: {text}")
        """
        while not self.q.empty():
            try:
                self.q.get_nowait()
            except queue.Empty:
                break

        self.rec.Reset()
        print("\nYou (speak or type): ", end="", flush=True)

        speech_started = False
        accumulated_chunks: list[str] = []
        recorded_audio_chunks: list[bytes] = []
        pre_speech_buffer: deque[bytes] = deque(maxlen=3)
        last_speech_time = time.time()

        try:
            with sd.RawInputStream(
                samplerate=16000,
                blocksize=4000,
                dtype="int16",
                channels=1,
                callback=self.callback,
            ):
                while True:
                    if allow_keyboard:
                        rlist, _, _ = select.select([sys.stdin], [], [], 0.03)
                        if rlist:
                            line = sys.stdin.readline()
                            if line:
                                text = line.strip()
                                if text:
                                    return text
                                print("\rYou (speak or type): ", end="", flush=True)

                    while not self.q.empty():
                        data = self.q.get_nowait()
                        if not speech_started:
                            pre_speech_buffer.append(data)
                        else:
                            recorded_audio_chunks.append(data)

                        if self.rec.AcceptWaveform(data):
                            res = json.loads(self.rec.Result())
                            chunk_text = res.get("text", "").strip()
                            if chunk_text:
                                if not speech_started:
                                    speech_started = True
                                    recorded_audio_chunks = list(pre_speech_buffer)
                                last_speech_time = time.time()
                                accumulated_chunks.append(chunk_text)
                                current_disp = " ".join(accumulated_chunks)
                                disp_text = _truncate_to_terminal_width(current_disp, prefix="You: ")
                                print(f"\rYou: {disp_text} \033[K", end="", flush=True)
                        else:
                            part_res = json.loads(self.rec.PartialResult())
                            partial = part_res.get("partial", "").strip()
                            if partial:
                                if not speech_started:
                                    speech_started = True
                                    recorded_audio_chunks = list(pre_speech_buffer)
                                last_speech_time = time.time()
                                current_disp = " ".join(accumulated_chunks + [partial])
                                disp_text = _truncate_to_terminal_width(current_disp, prefix="You: ")
                                print(f"\rYou: {disp_text} \033[K", end="", flush=True)

                    if speech_started:
                        if time.time() - last_speech_time >= timeout_silence:
                            final_res = json.loads(self.rec.FinalResult())
                            final_extra = final_res.get("text", "").strip()
                            if final_extra:
                                accumulated_chunks.append(final_extra)

                            full_utterance = " ".join(accumulated_chunks).strip()

                            # Refine with Whisper model if available for maximum accuracy
                            if self.whisper_model is not None and recorded_audio_chunks:
                                try:
                                    raw_pcm = b"".join(recorded_audio_chunks)
                                    audio_int16 = np.frombuffer(raw_pcm, dtype=np.int16)
                                    if audio_int16.size > 0:
                                        audio_float = audio_int16.astype(np.float32) / 32768.0
                                        w_res = self.whisper_model.transcribe(
                                            audio_float,
                                            language="fr",
                                            fp16=False,
                                            task="transcribe",
                                            condition_on_previous_text=False,
                                            temperature=0.0,
                                        )
                                        whisper_text = (w_res.get("text") or "").strip()
                                        if whisper_text:
                                            full_utterance = whisper_text
                                except Exception as exc:
                                    logger.warning("Whisper transcription fallback to Vosk: %s", exc)

                            if full_utterance:
                                print(f"\r\033[KYou: {full_utterance}")
                                return full_utterance

                            speech_started = False
                            accumulated_chunks = []
                            recorded_audio_chunks = []
                            pre_speech_buffer.clear()
                            print("\r\033[KYou (speak or type): ", end="", flush=True)

                    time.sleep(0.01)

        except KeyboardInterrupt:
            print("\nInput interrupted.")
            return "exit"
        except Exception as exc:
            logger.error("Audio capture exception: %s", exc)
            return input().strip()

    listen_user_turn = listen

    def start_listening(self):
        """
        Start the blocking microphone capture and transcription loop.

        Processes audio chunks in a loop, streams live partial results to stdout,
        and saves completed paragraphs to :attr:`json_path` after 3 seconds of silence.

        :raises KeyboardInterrupt: Caught internally to perform a final save.

        **Usage example**::

            stt = SpeechToText()
            stt.start_listening()
        """
        self.show_listening()
        self.last_speech_time = time.time()

        try:
            with sd.RawInputStream(
                samplerate=16000,
                blocksize=8000,
                dtype="int16",
                channels=1,
                callback=self.callback,
            ):
                while True:
                    try:
                        data = self.q.get(timeout=0.1)

                        if self.rec.AcceptWaveform(data):
                            result = json.loads(self.rec.Result())
                            text = result.get("text", "").strip()
                            if text:
                                self.is_user_speaking = True
                                if hasattr(self, "interrupt"):
                                    self.interrupt()

                                self.hide_listening()
                                self.current_paragraph += text + " "
                                disp_text = _truncate_to_terminal_width(self.current_paragraph.strip())
                                print(f"\r{disp_text} \033[K", end="", flush=True)
                                self.last_speech_time = time.time()
                        else:
                            partial = json.loads(self.rec.PartialResult()).get("partial", "").strip()
                            if partial:
                                if len(partial) > 2:
                                    self.is_user_speaking = True
                                    if hasattr(self, "interrupt"):
                                        self.interrupt()

                                self.hide_listening()
                                current_disp = (self.current_paragraph + partial).strip()
                                disp_text = _truncate_to_terminal_width(current_disp)
                                print(f"\r{disp_text} \033[K", end="", flush=True)
                                self.last_speech_time = time.time()

                    except queue.Empty:
                        pass

                    if self.current_paragraph and (time.time() - self.last_speech_time > 3.0):
                        self.save_transcription()
                        print()
                        self.show_listening()
                        self.last_speech_time = time.time()
                        self.is_user_speaking = False

        except KeyboardInterrupt:
            print("\nStopping listening. Saving in progress...")
            self.save_transcription(final=True)


@dataclass
class TextToSpeech:
    """
    Offline text-to-speech synthesiser backed by Piper.

    Loads a Piper ONNX voice model, synthesises speech into an in-memory WAV buffer,
    plays audio through sounddevice, streams words synchronously to stdout, and optionally
    updates a holographic visualizer with real audio RMS energy.

    :cvar MODEL_PATH: Relative path to the default Piper ONNX voice model.
    :type MODEL_PATH: pathlib.Path
    :param voice: Loaded Piper voice instance used for speech synthesis.
    :type voice: piper.voice.PiperVoice
    :param hologram: Optional hologram controller to pulse in sync with speech amplitude.
    :type hologram: object | None

    **Usage example**::

        tts = TextToSpeech()
        tts.speak("Hello, I am your voice assistant.")
    """

    MODEL_PATH: ClassVar[Path] = BASE_DIR / "model" / "piper" / "fr_FR-upmc-medium.onnx"
    voice: PiperVoice = field(default_factory=lambda: PiperVoice.load(str(TextToSpeech.MODEL_PATH)))
    hologram: object = None
    _interrupt_speak: bool = field(default=False, init=False)

    def __post_init__(self):
        """
        Cooperative ``__post_init__`` terminus for the MRO chain.
        """

    def interrupt(self):
        """
        Interrupt ongoing speech synthesis and audio playback immediately.

        **Usage example**::

            tts = TextToSpeech()
            tts.interrupt()
        """
        self._interrupt_speak = True
        try:
            sd.stop()
        except Exception as exc:
            logger.debug("Error stopping sounddevice stream: %s", exc)

    def speak(self, text: str, prefix: str = ""):
        """
        Synthesise *text*, play audio, and stream words synchronously to the terminal.

        1. Filters thinking blocks (e.g. ``<think>...</think>``).
        2. Synthesises the utterance to WAV using Piper.
        3. Starts sounddevice playback.
        4. Streams words to stdout proportional to duration and word lengths.
        5. Computes audio RMS energy and pushes amplitude updates to the hologram.

        :param text: Text to synthesise and speak.
        :type text: str
        :param prefix: Optional prefix to print before streaming words (e.g. ``"JARVIS: "``).
        :type prefix: str

        **Usage example**::

            tts = TextToSpeech()
            tts.speak("Bonjour Monsieur.", prefix="JARVIS: ")
        """
        if not text or not text.strip():
            return

        # Strip think blocks, markdown asterisks, backticks, bullets, and headers
        clean_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        clean_text = re.sub(r"```[\s\S]*?```", "", clean_text)
        clean_text = re.sub(r"`([^`]+)`", r"\1", clean_text)
        clean_text = re.sub(r"\*{1,3}([^\*]+)\*{1,3}", r"\1", clean_text)
        clean_text = re.sub(r"_{1,3}([^_]+)_{1,3}", r"\1", clean_text)
        clean_text = clean_text.replace("*", "")
        clean_text = re.sub(r"^\s*#{1,6}\s+", "", clean_text, flags=re.MULTILINE)
        clean_text = re.sub(r"^\s*[-+]\s+", "", clean_text, flags=re.MULTILINE)
        clean_text = re.sub(r"\[([^\]]+)\]\([^\)]+\)", r"\1", clean_text)
        clean_text = re.sub(r"\n+", " ", clean_text)
        clean_text = re.sub(r"\s{2,}", " ", clean_text).strip()

        if not clean_text:
            return

        self._interrupt_speak = False

        try:
            buf = io.BytesIO()
            with wave.open(buf, "wb") as wav_file:
                self.voice.synthesize_wav(clean_text, wav_file)
            buf.seek(0)
            data, sr = sf.read(buf, dtype="float32")
        except Exception as err:
            logger.error("TTS synthesis error: %s", err)
            print(f"{prefix}{clean_text}")
            return

        duration = len(data) / sr
        words = clean_text.split()
        if not words:
            return

        weights = [len(w) + 1 for w in words]
        total_weight = sum(weights) or 1
        word_delays = [duration * w / total_weight for w in weights]

        if self.hologram and hasattr(self.hologram, "set_speaking"):
            self.hologram.set_speaking(True)

        if prefix:
            print(prefix, end="", flush=True)

        try:
            sd.play(data, sr)

            fps = 40
            frame_samples = max(1, int(sr / fps))
            current_sample = 0

            for i, word in enumerate(words):
                if self._interrupt_speak:
                    break

                print(f"{word} ", end="", flush=True)
                word_time = word_delays[i]
                t_end = time.time() + word_time

                while time.time() < t_end and not self._interrupt_speak:
                    chunk = data[current_sample:current_sample + frame_samples]
                    if len(chunk) > 0 and self.hologram and hasattr(self.hologram, "push_amplitude"):
                        rms = float(np.sqrt(np.mean(chunk ** 2)))
                        self.hologram.push_amplitude(min(1.0, rms / 0.12))
                    current_sample += frame_samples
                    time.sleep(1.0 / fps)

            if not self._interrupt_speak:
                while sd.get_stream() and sd.get_stream().active and not self._interrupt_speak:
                    time.sleep(0.02)

        except Exception as exc:
            logger.error("Audio playback error: %s", exc)
        finally:
            try:
                sd.stop()
            except Exception:
                pass
            self._interrupt_speak = True
            if self.hologram and hasattr(self.hologram, "set_speaking"):
                self.hologram.set_speaking(False)
            print()


@dataclass
class SpeechToTextToSpeech(SpeechToText, TextToSpeech):
    """
    Unified voice pipeline composing speech recognition (Vosk + Whisper) and speech synthesis (Piper).

    Inherits :class:`SpeechToText` for microphone streaming capture and high-accuracy Whisper
    refinement, and :class:`TextToSpeech` for offline Piper voice synthesis and real-time
    holographic HUD synchronization.

    :param whisper_model_name: Default Whisper model size (defaults to ``"medium"``).
    :type whisper_model_name: str
    :param whisper_device: Target compute device for Whisper (defaults to ``"cpu"``).
    :type whisper_device: str

    **Usage example**::

        from speech2text2speech import SpeechToTextToSpeech

        voice_engine = SpeechToTextToSpeech.create()
        user_turn = voice_engine.listen()
        voice_engine.speak(f"Received: {user_turn}", prefix="JARVIS: ")
    """

    whisper_model_name: str = WHISPER_MODEL_NAME
    whisper_device: str = WHISPER_DEVICE

    def __post_init__(self):
        """
        Initialize base components and automatically load Whisper model if not already set.
        """
        super().__post_init__()
        if self.whisper_model is None and self.whisper_model_name:
            self.whisper_model = load_whisper_model(
                self.whisper_model_name, device=self.whisper_device
            )

    @classmethod
    def create(
        cls,
        hologram: object | None = None,
        whisper_model_name: str = WHISPER_MODEL_NAME,
        whisper_device: str = WHISPER_DEVICE,
    ) -> "SpeechToTextToSpeech":
        """
        Factory method to instantiate a fully configured unified voice engine.

        :param hologram: Optional hologram HUD controller to synchronize with voice.
        :type hologram: object | None
        :param whisper_model_name: Name of the Whisper model to load (defaults to ``"medium"``).
        :type whisper_model_name: str
        :param whisper_device: Device for Whisper computation (defaults to ``"cpu"``).
        :type whisper_device: str
        :return: Instantiated and configured SpeechToTextToSpeech instance.
        :rtype: SpeechToTextToSpeech

        **Usage example**::

            from speech2text2speech import SpeechToTextToSpeech

            engine = SpeechToTextToSpeech.create(hologram=None)
        """
        whisper_model = load_whisper_model(whisper_model_name, device=whisper_device)
        return cls(
            hologram=hologram,
            whisper_model=whisper_model,
            whisper_model_name=whisper_model_name,
            whisper_device=whisper_device,
        )

    def setup(self):
        """
        Continuously speak replicas and listen for speech interruptions.

        **Usage example**::

            agent = SpeechToTextToSpeech()
            agent.setup()
        """
        with open(BASE_DIR / "replic.json", "r", encoding="utf-8") as f:
            replics = json.load(f)

        threading.Thread(target=self.start_listening, daemon=True).start()

        try:
            idx = 0
            while True:
                if not getattr(self, "is_user_speaking", False):
                    replic = replics[idx]
                    self.speak(replic)
                    idx = (idx + 1) % len(replics)
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nStopping setup...")


class JarvisActionVoiceCallback(BaseCallbackHandler):
    """
    LangChain Callback handler that announces tool execution steps verbally via JARVIS TTS.

    Produces real-time, context-aware French spoken status updates as JARVIS performs actions.
    Suppresses consecutive duplicate tool announcements to ensure fluent, elegant dialogue.

    :param voice_engine: Optional SpeechToTextToSpeech instance used to speak aloud.
    :type voice_engine: object | None

    **Usage example**::

        from speech2text2speech.main import JarvisActionVoiceCallback, SpeechToTextToSpeech

        voice_engine = SpeechToTextToSpeech.create()
        cb = JarvisActionVoiceCallback(voice_engine=voice_engine)
    """

    def __init__(self, voice_engine: object | None = None):
        super().__init__()
        self.voice_engine = voice_engine
        self._last_spoken_tool: str | None = None
        self._last_spoken_message: str | None = None

    def reset(self) -> None:
        """
        Reset the consecutive tool history between user conversation turns.

        **Usage example**::

            cb = JarvisActionVoiceCallback()
            cb.reset()
        """
        self._last_spoken_tool = None
        self._last_spoken_message = None

    def on_tool_start(self, serialized: dict, input_str: str | dict, **kwargs) -> None:
        """
        Triggered when an agent tool is invoked to provide immediate verbal feedback.

        :param serialized: Tool serialization dictionary containing the tool name.
        :type serialized: dict
        :param input_str: Arguments passed to the tool as a dict or JSON string.
        :type input_str: str | dict

        **Usage example**::

            cb = JarvisActionVoiceCallback()
            cb.on_tool_start({"name": "search_files"}, {"query": "Pirates"})
        """
        tool_name = serialized.get("name") or serialized.get("id") or ""

        # Suppress consecutive duplicate tool announcements
        if self._last_spoken_tool == tool_name:
            return

        inputs: dict = {}
        if isinstance(input_str, dict):
            inputs = input_str
        elif isinstance(input_str, str):
            try:
                inputs = json.loads(input_str)
            except Exception:
                inputs = {"raw": input_str}

        message = ""
        if tool_name == "search_files":
            query = inputs.get("query") or ""
            target_dir = inputs.get("search_directory") or ""
            if query and target_dir:
                message = f"Recherche de {query} dans vos dossiers {target_dir}, Monsieur."
            elif query:
                message = f"Localisation des fichiers correspondants à {query}, Monsieur."
            else:
                message = "Analyse de vos archives en cours, Monsieur."

        elif tool_name == "play_media":
            file_path = inputs.get("file_path") or ""
            player = inputs.get("player") or "VLC"
            filename = Path(file_path).name if file_path else ""
            if filename:
                message = f"Initialisation de la lecture de {filename} avec {player}, Monsieur."
            else:
                message = f"Lancement de la lecture avec {player}, Monsieur."

        elif tool_name == "list_directory":
            dir_path = inputs.get("directory_path") or ""
            if dir_path:
                message = f"Exploration du répertoire {dir_path}, Monsieur."
            else:
                message = "Consultation du dossier en cours, Monsieur."

        elif tool_name == "read_file":
            file_path = inputs.get("file_path") or ""
            filename = Path(file_path).name if file_path else ""
            if filename:
                message = f"Analyse du contenu de {filename}, Monsieur."
            else:
                message = "Lecture du fichier en cours, Monsieur."

        elif tool_name == "calculate":
            message = "Calcul en cours, Monsieur."

        elif tool_name == "system_metrics":
            message = "Vérification des constantes du système, Monsieur."

        elif tool_name == "get_weather":
            city = inputs.get("city") or "Paris"
            message = f"Consultation du bulletin météo pour {city}, Monsieur."

        elif tool_name == "manage_notes":
            action = inputs.get("action") or ""
            if action == "add":
                message = "Enregistrement dans votre journal de notes, Monsieur."
            elif action == "list":
                message = "Récupération de vos notes personnelles, Monsieur."
            elif action == "clear":
                message = "Suppression de vos notes archivées, Monsieur."
            else:
                message = "Gestion des notes en cours, Monsieur."

        elif tool_name == "open_app_or_url":
            target = inputs.get("target") or ""
            if target:
                message = f"Ouverture immédiate de {target}, Monsieur."
            else:
                message = "Lancement de l'application demandée, Monsieur."

        elif tool_name == "get_tech_news":
            topic = inputs.get("topic") or ""
            if topic:
                message = f"Recherche des dernières actualités technologiques pour {topic}, Monsieur."
            else:
                message = "Analyse des flux d'actualités technologiques et de votre stack, Monsieur."

        elif tool_name == "get_world_news":
            region = inputs.get("region_or_topic") or ""
            if region:
                message = f"Consultation des dernières dépêches pour {region}, Monsieur."
            else:
                message = "Revue des actualités mondiales et géopolitiques, Monsieur."

        if message:
            if message == self._last_spoken_message:
                return

            self._last_spoken_tool = tool_name
            self._last_spoken_message = message

            if self.voice_engine and hasattr(self.voice_engine, "speak"):
                self.voice_engine.speak(message, prefix="JARVIS: ")
            else:
                print(f"JARVIS: {message}")


if __name__ == "__main__":
    import argparse

    from vosk import SetLogLevel

    parser = argparse.ArgumentParser(description="Speech to Text and Text to Speech")
    parser.add_argument("--prod", action="store_true", help="Run in production mode (disables logs)")
    args = parser.parse_args()

    log_level = logging.WARNING if args.prod else logging.DEBUG
    logging.basicConfig(level=log_level, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    if args.prod:
        SetLogLevel(-1)

    from speech2text2speech.hologram import JarvisHologram, attach_to_tts

    stts = SpeechToTextToSpeech()

    try:
        hologram = JarvisHologram()
        hologram.start()
        attach_to_tts(hologram, stts)
    except Exception as e:
        logger.critical("Error starting hologram: %s", e)

    stts.setup()
