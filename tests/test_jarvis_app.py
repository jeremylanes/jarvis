"""Unit tests for the :mod:`jarvis.app` orchestrator and CLI entrypoint.

Verifies ``JarvisOS`` dependency wiring, dynamic LLM event verbalization
(zero hardcoded spoken persona sentences), slash command execution,
turn lifecycle, proactive scheduler/watchdog callbacks, and clean shutdown.

**Usage example**::

    PYTHONPATH=src python3 -m unittest tests.test_jarvis_app -v
"""

from __future__ import annotations

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from rich.console import Console

from jarvis.app import JarvisOS, main
from jarvis.brain import JarvisBrain, ModelManager
from jarvis.config import JarvisConfig
from jarvis.memory import ConversationHistory, MemoryStore
from jarvis.scheduler import JarvisScheduler, SystemWatchdog


def _make_fake_console() -> tuple[Console, io.StringIO]:
    """Create a Rich console capturing output to an in-memory buffer.

    :return: Tuple ``(console, buffer)``.
    :rtype: tuple[rich.console.Console, io.StringIO]

    **Usage example**::

        console, buf = _make_fake_console()
        console.print("ready")
    """
    buf = io.StringIO()
    return Console(file=buf, force_terminal=False, color_system=None, width=100), buf


class TestJarvisOS(unittest.TestCase):
    """Isolated offline tests for :class:`jarvis.app.JarvisOS`.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestJarvisOS)
        unittest.TextTestRunner().run(suite)
    """

    def setUp(self) -> None:
        """Create temporary SQLite databases and mocked collaborators for each test.

        **Usage example**::

            # Invoked automatically by unittest before each test method.
            pass
        """
        self._tmpdir = TemporaryDirectory()
        root = Path(self._tmpdir.name)
        self.config = JarvisConfig(
            provider="ollama",
            ollama_model="ornith:9b",
            enable_hud=False,
            enable_watchdog=False,
            text_only=True,
            db_path=root / "jarvis.db",
            notes_path=root / "notes.json",
        )
        self.memory_store = MemoryStore(self.config.db_path)
        self.history = ConversationHistory(self.config.db_path, max_messages=10)
        self.scheduler = JarvisScheduler(self.config.db_path)
        self.watchdog = SystemWatchdog(enabled=False)
        self.model_manager = ModelManager(
            provider="ollama",
            model="ornith:9b",
            llm_factory=lambda **kw: MagicMock(**kw),
        )
        self.brain = MagicMock(spec=JarvisBrain)
        self.brain.ask.return_value = "Diagnostics termines."
        self.brain.verbalize.return_value = "Systemes operationnels."
        self.hologram = MagicMock()
        self.voice = MagicMock()
        self.voice.speak.return_value = True
        self.console, self.output = _make_fake_console()

    def tearDown(self) -> None:
        """Release SQLite resources and clean up temporary test directory.

        **Usage example**::

            # Invoked automatically by unittest after each test method.
            pass
        """
        self.watchdog.stop()
        self.scheduler.close()
        self.history.close()
        self.memory_store.close()
        self._tmpdir.cleanup()

    def _build_os(self, with_voice: bool = False, with_hologram: bool = False) -> JarvisOS:
        """Instantiate :class:`JarvisOS` with injected test doubles.

        :param with_voice: Inject mocked voice engine when True.
        :type with_voice: bool
        :param with_hologram: Inject mocked hologram controller when True.
        :type with_hologram: bool
        :return: Configured ``JarvisOS`` instance.
        :rtype: JarvisOS

        **Usage example**::

            app = self._build_os(with_voice=True)
        """
        return JarvisOS(
            config=self.config,
            memory_store=self.memory_store,
            history=self.history,
            scheduler=self.scheduler,
            watchdog=self.watchdog,
            model_manager=self.model_manager,
            brain=self.brain,
            hologram=self.hologram if with_hologram else None,
            voice=self.voice if with_voice else None,
            console=self.console,
        )

    def test_startup_uses_dynamic_brain_verbalize_not_hardcoded_phrase(self) -> None:
        """Verify startup greeting is generated via ``brain.verbalize`` and spoken/printed.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        app = self._build_os(with_voice=True, with_hologram=True)
        app.start()
        try:
            self.brain.verbalize.assert_called()
            event_arg = self.brain.verbalize.call_args[0][0]
            self.assertIn("startup", event_arg)
            self.voice.speak.assert_called_with("Systemes operationnels.", prefix="JARVIS: ")
            self.assertEqual(self.voice.on_wake, app._handle_wake_ack)
        finally:
            app.shutdown(announce=False)

    def test_handle_turn_syncs_hologram_history_and_voice(self) -> None:
        """Verify ``handle_turn`` transitions HUD, records history, speaks, and refreshes wake window.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        app = self._build_os(with_voice=True, with_hologram=True)
        reply = app.handle_turn("Verifie le systeme")

        self.assertEqual(reply, "Diagnostics termines.")
        self.brain.ask.assert_called_once()
        self.assertEqual(len(self.history), 2)
        self.voice.speak.assert_called_once_with("Diagnostics termines.", prefix="JARVIS: ")
        self.voice.refresh_active_window.assert_called_once()
        state_calls = [call.args[0] for call in self.hologram.set_state.call_args_list]
        self.assertEqual(state_calls[0], "thinking")
        self.assertEqual(state_calls[-1], "idle")

    def test_handle_turn_reports_explicit_notice_on_empty_reply(self) -> None:
        """Verify ``handle_turn`` prints an explicit diagnostic instead of failing silently.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        self.brain.ask.return_value = ""
        app = self._build_os()
        reply = app.handle_turn("Cree le projet")
        self.assertEqual(reply, "")
        self.assertIn("No response", self.output.getvalue())

    def test_slash_commands_help_status_provider_model_and_models(self) -> None:
        """Verify core slash commands update state and render clean output without errors.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        app = self._build_os()
        self.assertTrue(app.handle_slash_command("/help"))
        self.assertTrue(app.handle_slash_command("/status"))
        self.assertIn("ollama", self.output.getvalue())

        self.assertTrue(app.handle_slash_command("/provider gemini gemini-2.5-pro"))
        self.assertEqual(self.model_manager.provider, "gemini")
        self.assertEqual(self.model_manager.model, "gemini-2.5-pro")

        self.assertTrue(app.handle_slash_command("/model gemini-2.5-flash"))
        self.assertEqual(self.model_manager.model, "gemini-2.5-flash")

        with patch("jarvis.app.list_ollama_models", return_value=["ornith:9b"]):
            self.assertTrue(app.handle_slash_command("/models"))
        self.assertIn("ornith:9b", self.output.getvalue())

    def test_slash_commands_memory_timers_clear_wake_watchdog_and_quit(self) -> None:
        """Verify stateful slash commands mutate stores, toggles, and trigger clean exit.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        app = self._build_os(with_voice=True)
        self.memory_store.remember("workspace", "projects_dir", "/tmp/work")
        item = self.scheduler.add_timer(120.0, label="build")
        self.history.add_turn("Hello", "Ready")

        self.assertTrue(app.handle_slash_command("/memory list"))
        self.assertIn("projects_dir", self.output.getvalue())

        self.assertTrue(app.handle_slash_command("/memory forget projects_dir"))
        self.assertEqual(self.memory_store.list_all(), [])

        self.assertTrue(app.handle_slash_command("/timers"))
        self.assertIn("build", self.output.getvalue())
        self.assertTrue(app.handle_slash_command(f"/timers cancel {item.id}"))
        self.assertEqual(self.scheduler.list_items(), [])

        self.assertTrue(app.handle_slash_command("/clear"))
        self.assertEqual(len(self.history), 0)
        self.brain.reset_thread.assert_called_once()

        self.assertTrue(app.handle_slash_command("/wake on"))
        self.assertTrue(self.config.wake_word_enabled)
        self.voice.set_wake_word_enabled.assert_called_with(True)

        self.assertTrue(app.handle_slash_command("/watchdog on"))
        self.assertTrue(self.watchdog.enabled)

        self.assertFalse(app.handle_slash_command("/quit"))

    def test_proactive_scheduler_and_watchdog_alerts_verbalize_and_pulse(self) -> None:
        """Verify scheduler and watchdog alerts pulse HUD, notify desktop, and verbalize dynamically.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        app = self._build_os(with_voice=True, with_hologram=True)
        with patch("jarvis.app._send_desktop_notification") as mock_notify:
            app._handle_scheduler_trigger("tea", "timer_elapsed label=tea duration_seconds=30")
            app._handle_watchdog_alert("ram_high", "ram=95%")

        self.assertEqual(mock_notify.call_count, 2)
        self.assertEqual(self.hologram.pulse.call_count, 2)
        self.hologram.pulse.assert_called_with(0.85)
        self.assertEqual(self.brain.verbalize.call_count, 2)
        self.assertEqual(self.voice.speak.call_count, 2)

    def test_run_loop_processes_text_and_exits_cleanly_on_quit(self) -> None:
        """Verify ``run()`` dispatches a user prompt then exits cleanly on ``/quit``.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        inputs = iter(["Quel temps fait-il ?", "/quit"])
        app = JarvisOS(
            config=self.config,
            memory_store=self.memory_store,
            history=self.history,
            scheduler=self.scheduler,
            watchdog=self.watchdog,
            model_manager=self.model_manager,
            brain=self.brain,
            console=self.console,
            input_fn=lambda _prompt: next(inputs),
        )
        app.run()

        self.brain.ask.assert_called_once()
        self.assertIn("Diagnostics termines.", self.output.getvalue())
        verbalize_events = [call.args[0] for call in self.brain.verbalize.call_args_list]
        self.assertTrue(any("startup" in event for event in verbalize_events))
        self.assertTrue(any("shutdown" in event for event in verbalize_events))

    def test_main_returns_nonzero_on_invalid_cli_config(self) -> None:
        """Verify CLI ``main()`` reports configuration errors explicitly with exit code 1.

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        with patch("jarvis.config._load_default_env_files"):
            code = main(["--temperature", "9.9"])
        self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
