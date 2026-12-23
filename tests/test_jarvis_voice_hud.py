"""
Unit tests for the J.A.R.V.I.S. Voice Engine and Hologram HUD modules.

Covers acoustic model path resolution, accent-insensitive wake-word extraction,
sentence splitting for pipelined TTS, CPU Whisper caching, the LangChain
:class:`jarvis.voice.HologramToolCallback`, :class:`jarvis.voice.VoiceEngine`
(pipelined synthesis, barge-in ``KeyboardInterrupt`` recovery, VAD gating,
cooldowns, keyboard bypass, wake-word grace window), and the 4-state PySide6
hologram controller and headless offscreen PNG preview renderer.

**Usage example**::

    QT_QPA_PLATFORM=offscreen PYTHONPATH=src python3 -m unittest tests.test_jarvis_voice_hud -v
"""

import io
import json
import os
import tempfile
import threading
import time
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from jarvis.hologram import (
    CODE_TO_STATE,
    HOLOGRAM_STATES,
    STATE_TO_CODE,
    JarvisHologram,
    JarvisWidget,
    attach_to_tts,
    render_state_preview,
)
from jarvis.voice import (
    HologramToolCallback,
    VoiceEngine,
    extract_wake_command,
    load_whisper_model,
    resolve_model_path,
    split_sentences,
)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _make_pcm_chunk(amplitude: float = 0.25, samples: int = 1600) -> bytes:
    """Create a synthetic mono 16-bit PCM audio chunk at a given amplitude.

    :param amplitude: Normalized peak sine amplitude in [0.0, 1.0].
    :type amplitude: float
    :param samples: Number of PCM samples to generate.
    :type samples: int
    :return: Raw little-endian int16 PCM bytes.
    :rtype: bytes

    **Usage example**::

        pcm = _make_pcm_chunk(0.2, 1600)
    """
    t = np.linspace(0.0, 0.1, samples, endpoint=False)
    wave_data = (np.sin(2.0 * np.pi * 440.0 * t) * amplitude * 32767.0).astype(np.int16)
    return wave_data.tobytes()


class _FakeHologram:
    """In-memory hologram stub capturing states, amplitudes, and pulses.

    **Usage example**::

        holo = _FakeHologram()
        holo.set_state("thinking")
    """

    def __init__(self) -> None:
        """Initialize state, amplitude, and pulse tracking lists.

        **Usage example**::

            holo = _FakeHologram()
        """
        self.states: list[str] = []
        self.amplitudes: list[float] = []
        self.pulses: list[float] = []

    def set_state(self, state: str) -> None:
        """Record a hologram state transition.

        :param state: Target hologram state name.
        :type state: str

        **Usage example**::

            holo.set_state("speaking")
        """
        self.states.append(state)

    def push_amplitude(self, rms: float) -> None:
        """Record a normalized audio RMS amplitude value.

        :param rms: Clamped audio RMS level.
        :type rms: float

        **Usage example**::

            holo.push_amplitude(0.45)
        """
        self.amplitudes.append(rms)

    def pulse(self, intensity: float = 0.8) -> None:
        """Record a radial energy pulse event.

        :param intensity: Pulse intensity in [0.0, 1.0].
        :type intensity: float

        **Usage example**::

            holo.pulse(0.7)
        """
        self.pulses.append(intensity)


class _FakePiperVoice:
    """Minimal Piper voice stub writing valid synthetic WAV audio buffers.

    **Usage example**::

        voice = _FakePiperVoice()
        engine = VoiceEngine(voice=voice)
    """

    def __init__(self, sample_rate: int = 16000, duration_s: float = 0.04) -> None:
        """Configure synthetic WAV synthesis parameters.

        :param sample_rate: Output WAV sample rate in Hz.
        :type sample_rate: int
        :param duration_s: Duration of each synthesized sentence in seconds.
        :type duration_s: float

        **Usage example**::

            voice = _FakePiperVoice(sample_rate=16000, duration_s=0.05)
        """
        self.sample_rate = sample_rate
        self.duration_s = duration_s
        self.synthesized: list[str] = []

    def synthesize_wav(self, text: str, wav_file: wave.Wave_write) -> None:
        """Write a short mono 16-bit PCM sine wave into ``wav_file``.

        :param text: Input sentence text recorded for assertions.
        :type text: str
        :param wav_file: Open wave writer object.
        :type wav_file: wave.Wave_write

        **Usage example**::

            buf = io.BytesIO()
            with wave.open(buf, "wb") as wf:
                _FakePiperVoice().synthesize_wav("Hello", wf)
        """
        self.synthesized.append(text)
        num_samples = max(1, int(self.sample_rate * self.duration_s))
        pcm = _make_pcm_chunk(amplitude=0.35, samples=num_samples)
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(self.sample_rate)
        wav_file.writeframes(pcm)


class _DummyInputStream:
    """No-op context manager stub replacing ``sounddevice.RawInputStream``.

    **Usage example**::

        with _DummyInputStream(callback=cb):
            pass
    """

    def __init__(self, *args, **kwargs) -> None:
        """Store stream arguments without opening any audio device.

        :param args: Positional stream arguments.
        :param kwargs: Keyword stream arguments.

        **Usage example**::

            stream = _DummyInputStream(samplerate=16000)
        """
        self.callback = kwargs.get("callback")

    def __enter__(self) -> "_DummyInputStream":
        """Enter the dummy audio stream context.

        :return: Self reference.
        :rtype: _DummyInputStream

        **Usage example**::

            with _DummyInputStream() as s:
                assert s is not None
        """
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        """Exit the dummy audio stream context without suppressing exceptions.

        :param exc_type: Exception class if raised.
        :type exc_type: type | None
        :param exc_val: Exception instance if raised.
        :type exc_val: BaseException | None
        :param exc_tb: Traceback if raised.
        :type exc_tb: object | None
        :return: Always False.
        :rtype: bool

        **Usage example**::

            _DummyInputStream().__exit__(None, None, None)
        """
        return False


class TestModelPathResolution(unittest.TestCase):
    """Tests for :func:`jarvis.voice.resolve_model_path`.

    **Usage example**::

        unittest.main()
    """

    def test_prefers_jarvis_model_dir_over_legacy_fallback(self) -> None:
        """Resolve models from ``jarvis/model`` before falling back to legacy models.

        **Usage example**::

            TestModelPathResolution().test_prefers_jarvis_model_dir_over_legacy_fallback()
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            primary = root / "jarvis" / "model" / "demo.onnx"
            fallback = root / "speech2text2speech" / "model" / "demo.onnx"
            primary.parent.mkdir(parents=True)
            fallback.parent.mkdir(parents=True)
            primary.write_bytes(b"new")
            fallback.write_bytes(b"old")

            resolved = resolve_model_path("demo.onnx", src_root=root)
            self.assertEqual(resolved, primary)

    def test_falls_back_to_speech2text2speech_model_dir(self) -> None:
        """Fall back to ``speech2text2speech/model`` when ``jarvis/model`` lacks the file.

        **Usage example**::

            TestModelPathResolution().test_falls_back_to_speech2text2speech_model_dir()
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fallback = root / "speech2text2speech" / "model" / "piper" / "voice.onnx"
            fallback.parent.mkdir(parents=True)
            fallback.write_bytes(b"legacy")

            resolved = resolve_model_path(Path("piper") / "voice.onnx", src_root=root)
            self.assertEqual(resolved, fallback)

    def test_raises_file_not_found_when_missing_everywhere(self) -> None:
        """Raise FileNotFoundError explicitly when neither search path exists.

        **Usage example**::

            TestModelPathResolution().test_raises_file_not_found_when_missing_everywhere()
        """
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                resolve_model_path("nonexistent.onnx", src_root=Path(tmp))

    def test_default_workspace_models_resolve_via_fallback(self) -> None:
        """Resolve real workspace Vosk and Piper models via automatic fallback.

        **Usage example**::

            TestModelPathResolution().test_default_workspace_models_resolve_via_fallback()
        """
        from jarvis.voice import PIPER_MODEL_REL, VOSK_MODEL_REL

        vosk_path = resolve_model_path(VOSK_MODEL_REL)
        piper_path = resolve_model_path(PIPER_MODEL_REL)
        self.assertTrue(vosk_path.exists())
        self.assertTrue(piper_path.exists())


class TestWakeWordAndSentenceHelpers(unittest.TestCase):
    """Tests for wake-word extraction, sentence splitting, and Whisper caching.

    **Usage example**::

        unittest.main()
    """

    def test_extract_wake_command_longest_first_and_accent_insensitive(self) -> None:
        """Match longest wake phrase first while normalizing accents and trimming punctuation.

        **Usage example**::

            matched, cmd = extract_wake_command("Héy Jàrvis, check status", ["jarvis", "hey jarvis"])
        """
        wake_words = ["jarvis", "hey jarvis", "ok jarvis"]

        matched, cmd = extract_wake_command("Héy Jàrvis, check status now", wake_words)
        self.assertTrue(matched)
        self.assertEqual(cmd, "check status now")

        matched2, cmd2 = extract_wake_command("JARVIS: run diagnostics", wake_words)
        self.assertTrue(matched2)
        self.assertEqual(cmd2, "run diagnostics")

        matched3, cmd3 = extract_wake_command("Jarvis !", wake_words)
        self.assertTrue(matched3)
        self.assertEqual(cmd3, "")

        matched4, cmd4 = extract_wake_command("superjarvis test", wake_words)
        self.assertFalse(matched4)
        self.assertEqual(cmd4, "")

        matched5, cmd5 = extract_wake_command("", wake_words)
        self.assertFalse(matched5)
        self.assertEqual(cmd5, "")

    def test_split_sentences_merges_short_fragments(self) -> None:
        """Split long sentences while merging fragments shorter than 24 characters.

        **Usage example**::

            chunks = split_sentences("Short. This sentence is long enough to stand alone.")
        """
        self.assertEqual(split_sentences("   "), [])

        text = (
            "First full sentence with enough characters. "
            "Second complete sentence also has enough characters."
        )
        chunks = split_sentences(text)
        self.assertEqual(len(chunks), 2)

        short_lead = "Hi there. The acoustic pipeline is ready for active speech."
        merged_lead = split_sentences(short_lead)
        self.assertEqual(len(merged_lead), 1)
        self.assertIn("Hi there.", merged_lead[0])

        short_tail = "The acoustic pipeline is ready for active speech. Done."
        merged_tail = split_sentences(short_tail)
        self.assertEqual(len(merged_tail), 1)
        self.assertTrue(merged_tail[0].endswith("Done."))

    def test_load_whisper_model_defaults_to_cpu_and_caches(self) -> None:
        """Cache Whisper model instances and default strictly to CPU device.

        **Usage example**::

            TestWakeWordAndSentenceHelpers().test_load_whisper_model_defaults_to_cpu_and_caches()
        """
        import jarvis.voice as voice_mod

        voice_mod._whisper_model_cache.clear()
        fake_model = object()
        with patch.object(voice_mod.whisper, "load_model", return_value=fake_model) as loader:
            first = load_whisper_model("tiny")
            second = load_whisper_model("tiny")
            self.assertIs(first, fake_model)
            self.assertIs(second, fake_model)
            loader.assert_called_once_with("tiny", device="cpu")

        voice_mod._whisper_model_cache.clear()
        with patch.object(voice_mod.whisper, "load_model", side_effect=RuntimeError("boom")):
            failed = load_whisper_model("tiny", device="cpu")
            self.assertIsNone(failed)
        voice_mod._whisper_model_cache.clear()


class TestHologramToolCallback(unittest.TestCase):
    """Tests for :class:`jarvis.voice.HologramToolCallback`.

    **Usage example**::

        unittest.main()
    """

    def test_transitions_to_thinking_and_tracks_tools_without_tts(self) -> None:
        """Record invoked tools and set thinking state without speaking any canned phrase.

        **Usage example**::

            cb = HologramToolCallback(hologram=_FakeHologram())
            cb.on_tool_start({"name": "search"}, "query")
        """
        holo = _FakeHologram()
        cb = HologramToolCallback(hologram=holo)

        cb.on_tool_start({"name": "web_search"}, {"query": "weather"})
        cb.on_tool_start({"id": "system_info"}, {})

        self.assertEqual(holo.states, ["thinking", "thinking"])
        self.assertEqual(cb.invoked_tools, ["web_search", "system_info"])

        cb.reset()
        self.assertEqual(cb.invoked_tools, [])


class TestVoiceEngineSpeak(unittest.TestCase):
    """Tests for :meth:`jarvis.voice.VoiceEngine.speak` and barge-in handling.

    **Usage example**::

        unittest.main()
    """

    def test_speak_pipelines_sentences_strips_markdown_and_updates_hologram(self) -> None:
        """Synthesize cleaned sentences, push RMS amplitude, and return True on completion.

        **Usage example**::

            TestVoiceEngineSpeak().test_speak_pipelines_sentences_strips_markdown_and_updates_hologram()
        """
        holo = _FakeHologram()
        voice = _FakePiperVoice(duration_s=0.05)
        engine = VoiceEngine(voice=voice, hologram=holo)

        fake_stream = SimpleNamespace(active=False)
        text = (
            "<think>internal notes</think>"
            "**System status is completely nominal right now.** "
            "Check [documentation](https://example.com) for `details`."
        )
        with (
            patch("jarvis.voice.sd.play") as mock_play,
            patch("jarvis.voice.sd.stop") as mock_stop,
            patch("jarvis.voice.sd.get_stream", return_value=fake_stream),
        ):
            completed = engine.speak(text, prefix="JARVIS: ")

        self.assertTrue(completed)
        self.assertEqual(len(voice.synthesized), 2)
        self.assertNotIn("<think>", " ".join(voice.synthesized))
        self.assertNotIn("**", " ".join(voice.synthesized))
        self.assertEqual(mock_play.call_count, 2)
        mock_stop.assert_called()
        self.assertEqual(holo.states[0], "speaking")
        self.assertEqual(holo.states[-1], "idle")
        self.assertGreater(len(holo.amplitudes), 0)

    def test_speak_empty_returns_true_without_playback(self) -> None:
        """Return True immediately on empty input without touching Piper or audio hardware.

        **Usage example**::

            TestVoiceEngineSpeak().test_speak_empty_returns_true_without_playback()
        """
        voice = _FakePiperVoice()
        engine = VoiceEngine(voice=voice)
        with patch("jarvis.voice.sd.play") as mock_play:
            self.assertTrue(engine.speak("   "))
        mock_play.assert_not_called()
        self.assertEqual(voice.synthesized, [])

    def test_speak_barge_in_keyboard_interrupt_returns_false_cleanly(self) -> None:
        """Catch KeyboardInterrupt inside speak, stop audio, reset hologram, and return False.

        **Usage example**::

            TestVoiceEngineSpeak().test_speak_barge_in_keyboard_interrupt_returns_false_cleanly()
        """
        holo = _FakeHologram()
        voice = _FakePiperVoice(duration_s=0.1)
        engine = VoiceEngine(voice=voice, hologram=holo)

        with (
            patch("jarvis.voice.sd.play", side_effect=KeyboardInterrupt),
            patch("jarvis.voice.sd.stop") as mock_stop,
        ):
            completed = engine.speak("Long spoken response that will be interrupted immediately.")

        self.assertFalse(completed)
        mock_stop.assert_called()
        self.assertEqual(holo.states[-1], "idle")

    def test_create_factory_configures_engine_with_mocked_models(self) -> None:
        """Instantiate VoiceEngine via create() with mocked Whisper, Vosk, and Piper loaders.

        **Usage example**::

            TestVoiceEngineSpeak().test_create_factory_configures_engine_with_mocked_models()
        """
        holo = _FakeHologram()
        fake_whisper = object()
        fake_vosk_model = object()
        fake_rec = MagicMock()
        fake_piper = _FakePiperVoice()

        with (
            patch("jarvis.voice.load_whisper_model", return_value=fake_whisper) as mock_w,
            patch("jarvis.voice.resolve_model_path", side_effect=[Path("/vosk"), Path("/piper.onnx")]),
            patch("jarvis.voice.Model", return_value=fake_vosk_model),
            patch("jarvis.voice.KaldiRecognizer", return_value=fake_rec),
            patch("jarvis.voice.PiperVoice.load", return_value=fake_piper),
        ):
            engine = VoiceEngine.create(
                hologram=holo,
                whisper_model_name="small",
                whisper_device="cpu",
                wake_word_enabled=True,
                wake_words=["jarvis"],
                active_window_seconds=45.0,
            )

        mock_w.assert_called_once_with("small", device="cpu")
        self.assertIs(engine.hologram, holo)
        self.assertIs(engine.whisper_model, fake_whisper)
        self.assertIs(engine.voice, fake_piper)
        self.assertIs(engine.recognizer, fake_rec)
        self.assertTrue(engine.wake_word_enabled)
        self.assertEqual(engine.wake_words, ["jarvis"])
        self.assertEqual(engine.active_window_seconds, 45.0)

    def test_speak_concurrent_interrupt_does_not_deadlock_and_resets_amplitude(self) -> None:
        """Verify concurrent interrupt() during synthesis exits cleanly without deadlock.

        **Usage example**::

            TestVoiceEngineSpeak().test_speak_concurrent_interrupt_does_not_deadlock_and_resets_amplitude()
        """
        holo = _FakeHologram()
        engine = VoiceEngine(hologram=holo)
        started_synth = threading.Event()
        release_synth = threading.Event()

        def _slow_synth(_sentence: str):
            """Block synthesis briefly until interrupt triggers.

            :param _sentence: Input sentence.
            :type _sentence: str
            :return: Silent audio samples and sample rate.
            :rtype: tuple[numpy.ndarray, int]

            **Usage example**::

                # Internal test helper
                pass
            """
            started_synth.set()
            release_synth.wait(timeout=1.0)
            return np.zeros(1600, dtype=np.float32), 16000

        done = threading.Event()
        result_holder: list[bool] = []

        def _run_speak() -> None:
            """Run speak() on a worker thread and record its return flag.

            **Usage example**::

                # Internal test helper
                pass
            """
            with patch.object(engine, "_synthesize_sentence", side_effect=_slow_synth), patch("jarvis.voice.sd.stop"):
                result_holder.append(engine.speak("This sentence is interrupted mid synthesis."))
            done.set()

        worker = threading.Thread(target=_run_speak, daemon=True)
        worker.start()
        self.assertTrue(started_synth.wait(timeout=1.0))
        engine.interrupt()
        release_synth.set()
        self.assertTrue(done.wait(timeout=2.0), "VoiceEngine.speak() deadlocked on concurrent interrupt()")
        self.assertEqual(result_holder, [False])
        self.assertEqual(holo.amplitudes[-1], 0.0)
        self.assertEqual(holo.states[-1], "idle")


class TestVoiceEngineListen(unittest.TestCase):
    """Tests for :meth:`jarvis.voice.VoiceEngine.listen` behaviors.

    **Usage example**::

        unittest.main()
    """

    def test_keyboard_input_bypasses_wake_word_and_resets_hologram(self) -> None:
        """Return typed keyboard input directly even when wake-word mode is enabled.

        **Usage example**::

            TestVoiceEngineListen().test_keyboard_input_bypasses_wake_word_and_resets_hologram()
        """
        holo = _FakeHologram()
        rec = MagicMock()
        engine = VoiceEngine(recognizer=rec, hologram=holo, wake_word_enabled=True)
        fake_stdin = io.StringIO("status report\n")

        with (
            patch("jarvis.voice.sd.RawInputStream", _DummyInputStream),
            patch("jarvis.voice.sys.stdin", fake_stdin),
            patch("jarvis.voice.select.select", return_value=([fake_stdin], [], [])),
        ):
            result = engine.listen(timeout_silence=0.05, allow_keyboard=True)

        self.assertEqual(result, "status report")
        self.assertIn("idle", holo.states)
        self.assertGreater(engine._active_until, time.monotonic())

    def test_post_tts_cooldown_waits_before_listening(self) -> None:
        """Sleep for remaining post_tts_cooldown when listen() runs right after speak().

        **Usage example**::

            TestVoiceEngineListen().test_post_tts_cooldown_waits_before_listening()
        """
        rec = MagicMock()
        engine = VoiceEngine(recognizer=rec, post_tts_cooldown=0.4)
        engine._last_speak_end = time.monotonic()
        fake_stdin = io.StringIO("hello\n")

        with (
            patch("jarvis.voice.time.sleep") as mock_sleep,
            patch("jarvis.voice.sd.RawInputStream", _DummyInputStream),
            patch("jarvis.voice.sys.stdin", fake_stdin),
            patch("jarvis.voice.select.select", return_value=([fake_stdin], [], [])),
        ):
            result = engine.listen(timeout_silence=0.05, allow_keyboard=True)

        self.assertEqual(result, "hello")
        self.assertTrue(
            any(call.args and call.args[0] > 0.1 for call in mock_sleep.call_args_list),
            "Expected post_tts_cooldown sleep call",
        )

    def test_vad_gate_ignores_silent_chunks_and_wake_word_triggers_on_wake(self) -> None:
        """Filter low-RMS noise, trigger on_wake on wake-word alone, and accept follow-up.

        **Usage example**::

            TestVoiceEngineListen().test_vad_gate_ignores_silent_chunks_and_wake_word_triggers_on_wake()
        """
        holo = _FakeHologram()
        woke_events: list[bool] = []
        rec = MagicMock()

        # Sequence: silent chunk (ignored by VAD) -> loud "Jarvis" -> loud "open calendar"
        rec.AcceptWaveform.side_effect = [True, True]
        rec.Result.side_effect = [
            json.dumps({"text": "Jarvis"}),
            json.dumps({"text": "open calendar"}),
        ]
        rec.FinalResult.side_effect = [
            json.dumps({"text": ""}),
            json.dumps({"text": ""}),
        ]

        engine = VoiceEngine(
            recognizer=rec,
            hologram=holo,
            wake_word_enabled=True,
            wake_words=["jarvis"],
            min_speech_rms=0.05,
            post_tts_cooldown=0.0,
            on_wake=lambda: woke_events.append(True),
        )

        silent_chunk = _make_pcm_chunk(amplitude=0.002)
        loud_chunk_1 = _make_pcm_chunk(amplitude=0.30)
        loud_chunk_2 = _make_pcm_chunk(amplitude=0.30)

        def _feed_chunks_on_enter(self_stream: _DummyInputStream) -> _DummyInputStream:
            """Enqueue silent and initial loud chunks when entering the dummy audio stream.

            :param self_stream: Active dummy stream context.
            :type self_stream: _DummyInputStream
            :return: The dummy stream instance.
            :rtype: _DummyInputStream

            **Usage example**::

                # Patched onto _DummyInputStream.__enter__ during test
                pass
            """
            engine._audio_queue.put(silent_chunk)
            engine._audio_queue.put(loud_chunk_1)
            return self_stream

        original_on_wake = engine.on_wake

        def _on_wake_and_enqueue() -> None:
            """Invoke the original wake callback and enqueue the follow-up command audio.

            **Usage example**::

                # Assigned to engine.on_wake during test
                pass
            """
            if original_on_wake is not None:
                original_on_wake()
            engine._audio_queue.put(loud_chunk_2)

        engine.on_wake = _on_wake_and_enqueue

        with (
            patch.object(_DummyInputStream, "__enter__", _feed_chunks_on_enter),
            patch("jarvis.voice.sd.RawInputStream", _DummyInputStream),
            patch.object(engine, "speak") as mock_speak,
        ):
            captured = engine.listen(timeout_silence=0.02, allow_keyboard=False)

        self.assertEqual(captured, "open calendar")
        self.assertEqual(woke_events, [True])
        self.assertEqual(rec.AcceptWaveform.call_count, 2)
        mock_speak.assert_not_called()

    def test_set_wake_word_enabled_resets_active_window_when_disabled(self) -> None:
        """Toggle wake-word gating and clear active grace window upon disabling.

        **Usage example**::

            TestVoiceEngineListen().test_set_wake_word_enabled_resets_active_window_when_disabled()
        """
        engine = VoiceEngine(wake_word_enabled=True, active_window_seconds=20.0)
        engine.refresh_active_window()
        self.assertGreater(engine._active_until, 0.0)

        engine.set_wake_word_enabled(False)
        self.assertFalse(engine.wake_word_enabled)
        self.assertEqual(engine._active_until, 0.0)

    def test_whisper_refinement_and_fallback_to_vosk(self) -> None:
        """Use Whisper transcript when available and fall back to Vosk on Whisper errors.

        **Usage example**::

            TestVoiceEngineListen().test_whisper_refinement_and_fallback_to_vosk()
        """
        chunk = _make_pcm_chunk(amplitude=0.25)

        good_whisper = MagicMock()
        good_whisper.transcribe.return_value = {"text": "  Refined Whisper text  "}
        engine_ok = VoiceEngine(whisper_model=good_whisper)
        self.assertEqual(engine_ok._transcribe_with_whisper([chunk]), "Refined Whisper text")

        bad_whisper = MagicMock()
        bad_whisper.transcribe.side_effect = RuntimeError("decode failure")
        engine_err = VoiceEngine(whisper_model=bad_whisper)
        self.assertEqual(engine_err._transcribe_with_whisper([chunk]), "")


class TestHologramStatesAndController(unittest.TestCase):
    """Verify hologram state constants, controller API, clamping, and TTS attachment.

    **Usage example**::

        unittest.main()
    """

    def test_states_and_bidirectional_code_mappings(self) -> None:
        """Ensure all four canonical states exist with exact inverse code mappings.

        **Usage example**::

            TestHologramStatesAndController().test_states_and_bidirectional_code_mappings()
        """
        self.assertEqual(HOLOGRAM_STATES, ("idle", "listening", "thinking", "speaking"))
        self.assertEqual(set(STATE_TO_CODE.keys()), set(HOLOGRAM_STATES))
        for state, code in STATE_TO_CODE.items():
            self.assertEqual(CODE_TO_STATE[code], state)

    def test_controller_state_transitions_clamping_and_attach(self) -> None:
        """Verify JarvisHologram state transitions, clamping, pulse, and attach_to_tts.

        **Usage example**::

            TestHologramStatesAndController().test_controller_state_transitions_clamping_and_attach()
        """
        hologram = JarvisHologram()
        self.assertEqual(hologram.get_state(), "idle")

        for state in HOLOGRAM_STATES:
            hologram.set_state(state)
            self.assertEqual(hologram.get_state(), state)

        with self.assertRaises(ValueError):
            hologram.set_state("invalid_mode")

        hologram.set_speaking(True)
        self.assertEqual(hologram.get_state(), "speaking")
        hologram.set_speaking(False)
        self.assertEqual(hologram.get_state(), "idle")

        hologram.push_amplitude(-0.5)
        self.assertAlmostEqual(float(hologram._amp_val.value), 0.0, places=6)
        hologram.push_amplitude(2.5)
        self.assertAlmostEqual(float(hologram._amp_val.value), 1.0, places=6)

        seq_before = int(hologram._pulse_seq.value)
        hologram.pulse(1.4)
        self.assertEqual(int(hologram._pulse_seq.value), seq_before + 1)
        self.assertAlmostEqual(float(hologram._pulse_val.value), 1.0, places=6)

        target = SimpleNamespace(hologram=None)
        attach_to_tts(hologram, target)
        self.assertIs(target.hologram, hologram)


class TestHologramOffscreenRendering(unittest.TestCase):
    """Verify headless PySide6 rendering of all four hologram states.

    **Usage example**::

        unittest.main()
    """

    def test_render_state_preview_outputs_valid_png_for_all_states(self) -> None:
        """Render non-empty valid PNG previews for idle, listening, thinking, and speaking.

        **Usage example**::

            TestHologramOffscreenRendering().test_render_state_preview_outputs_valid_png_for_all_states()
        """
        png_sig = b"\x89PNG\r\n\x1a\n"
        with tempfile.TemporaryDirectory() as tmp:
            for state, amp in (
                ("idle", 0.0),
                ("listening", 0.25),
                ("thinking", 0.45),
                ("speaking", 0.85),
            ):
                out_path = Path(tmp) / f"{state}.png"
                result = render_state_preview(state=state, amplitude=amp, output_path=out_path)
                self.assertEqual(result, out_path)
                raw = out_path.read_bytes()
                self.assertGreater(len(raw), 1024)
                self.assertTrue(raw.startswith(png_sig))

            with self.assertRaises(ValueError):
                render_state_preview("unknown", 0.5, Path(tmp) / "bad.png")

    def test_widget_state_api_and_tick(self) -> None:
        """Exercise JarvisWidget state transitions, pulse, and animation tick offscreen.

        **Usage example**::

            TestHologramOffscreenRendering().test_widget_state_api_and_tick()
        """
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance() or QApplication([])
        self.assertIsNotNone(app)

        widget = JarvisWidget(start_timer=False)
        self.assertEqual(widget.get_state(), "idle")
        widget.set_state("thinking")
        self.assertEqual(widget.get_state(), "thinking")
        widget.pulse(0.85)
        widget._tick()
        with self.assertRaises(ValueError):
            widget.set_state("bad_state")
        widget.close()


if __name__ == "__main__":
    unittest.main()
