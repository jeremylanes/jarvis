"""Unit tests for the clean J.A.R.V.I.S. core package modules.

Covers configuration parsing and validation, SQLite WAL memory and conversation
history, unified scheduler and hardware watchdog, and the LLM brain/model manager.

**Usage example**::

    PYTHONPATH=src python3 -m unittest tests.test_jarvis_core -v
"""

from __future__ import annotations

import os
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from jarvis import (
    ConversationHistory,
    JarvisBrain,
    JarvisConfig,
    JarvisScheduler,
    MemoryStore,
    ModelManager,
    SystemWatchdog,
)
from jarvis.brain import (
    DEFAULT_GEMINI_MODELS,
    LLMProviderError,
    build_system_prompt,
    clean_response,
    create_llm,
    extract_message_text,
    list_gemini_models,
    list_ollama_models,
)
from jarvis.config import VALID_PROVIDERS
from jarvis.scheduler import WatchdogThresholds, parse_reminder_time


class TestJarvisConfig(unittest.TestCase):
    """Tests for :class:`jarvis.config.JarvisConfig`.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestJarvisConfig)
        unittest.TextTestRunner().run(suite)
    """

    def test_defaults_and_active_model(self) -> None:
        """Verify default values and active model selection for each provider.

        :return: None.
        :rtype: None

        **Usage example**::

            cfg = JarvisConfig()
            assert cfg.active_model() == "ornith:9b"
        """
        cfg = JarvisConfig()
        self.assertEqual(
            VALID_PROVIDERS,
            ("ollama", "gemini", "claude", "openai", "openrouter", "groq", "mistral", "deepseek"),
        )
        self.assertEqual(cfg.provider, "ollama")
        self.assertEqual(cfg.active_model(), "ornith:9b")
        self.assertEqual(cfg.ollama_num_ctx, 16384)
        self.assertFalse(cfg.ollama_reasoning)
        self.assertFalse(cfg.wake_word_enabled)
        self.assertEqual(cfg.active_window_seconds, 30.0)
        self.assertTrue(cfg.enable_hud)
        self.assertTrue(cfg.enable_watchdog)
        self.assertFalse(cfg.text_only)
        self.assertEqual(cfg.max_history_messages, 30)
        cfg.validate()

        gemini_cfg = JarvisConfig(provider="gemini")
        self.assertEqual(gemini_cfg.active_model(), "gemini-2.5-flash")
        gemini_cfg.validate()

    def test_external_providers_config_aliases_and_auto_detection(self) -> None:
        """Verify provider aliases, per-provider env models, and JARVIS_PROVIDER=auto detection.

        :return: None.
        :rtype: None

        **Usage example**::

            cfg = JarvisConfig.from_env_and_args([], env={"JARVIS_PROVIDER": "chatgpt"})
            assert cfg.provider == "openai"
        """
        cfg_chatgpt = JarvisConfig.from_env_and_args([], env={"JARVIS_PROVIDER": "chatgpt"})
        self.assertEqual(cfg_chatgpt.provider, "openai")
        self.assertEqual(cfg_chatgpt.active_model(), "gpt-4o-mini")

        cfg_anthropic = JarvisConfig.from_env_and_args(
            [],
            env={"JARVIS_PROVIDER": "anthropic", "JARVIS_CLAUDE_MODEL": "claude-opus-4-1"},
        )
        self.assertEqual(cfg_anthropic.provider, "claude")
        self.assertEqual(cfg_anthropic.active_model(), "claude-opus-4-1")

        cfg_auto_claude = JarvisConfig.from_env_and_args(
            [],
            env={"JARVIS_PROVIDER": "auto", "ANTHROPIC_API_KEY": "sk-ant-demo"},
        )
        self.assertEqual(cfg_auto_claude.provider, "claude")

        cfg_auto_openai = JarvisConfig.from_env_and_args(
            [],
            env={"JARVIS_PROVIDER": "auto", "OPENAI_API_KEY": "sk-demo"},
        )
        self.assertEqual(cfg_auto_openai.provider, "openai")

        cfg_auto_fallback = JarvisConfig.from_env_and_args([], env={"JARVIS_PROVIDER": "auto"})
        self.assertEqual(cfg_auto_fallback.provider, "ollama")

        cfg_groq = JarvisConfig.from_env_and_args(
            [],
            env={"JARVIS_PROVIDER": "groq", "JARVIS_MODEL": "llama-3.3-70b-versatile"},
        )
        self.assertEqual(cfg_groq.provider, "groq")
        self.assertEqual(cfg_groq.active_model(), "llama-3.3-70b-versatile")

    def test_validation_rejects_invalid_values(self) -> None:
        """Verify :meth:`JarvisConfig.validate` raises ValueError on invalid fields.

        :return: None.
        :rtype: None

        **Usage example**::

            JarvisConfig(provider="unknown").validate()
        """
        invalid_configs = [
            JarvisConfig(provider="unknown_provider"),
            JarvisConfig(ollama_model="   "),
            JarvisConfig(temperature=-0.1),
            JarvisConfig(temperature=2.5),
            JarvisConfig(temperature=float("nan")),
            JarvisConfig(ollama_num_ctx=128),
            JarvisConfig(wake_word=""),
            JarvisConfig(wake_words=[]),
            JarvisConfig(active_window_seconds=0.0),
            JarvisConfig(whisper_model=""),
            JarvisConfig(whisper_device=""),
            JarvisConfig(max_history_messages=0),
        ]
        for cfg in invalid_configs:
            with self.assertRaises(ValueError):
                cfg.validate()

    def test_load_env_file_parses_values_without_overriding_shell(self) -> None:
        """Verify load_env_file loads key-value pairs while preserving existing env vars.

        :return: None.
        :rtype: None

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        from jarvis.config import load_env_file

        with tempfile.TemporaryDirectory() as tmpdir:
            sample = Path(tmpdir) / "runtime_settings.txt"
            sample.write_text(
                "# Comment line\n"
                "GOOGLE_API_KEY=\"quoted-key\"\n"
                "TAVILY_API_KEY='single-quoted'\n"
                "SEARXNG_URL=http://localhost:8888\n"
                "export BRAVE_API_KEY=brave-val\n"
                "JARVIS_PROVIDER=gemini\n"
                "INVALID_LINE_WITHOUT_EQUALS\n",
                encoding="utf-8",
            )
            target: dict[str, str] = {"JARVIS_PROVIDER": "ollama"}
            loaded = load_env_file(sample, target_env=target)

        self.assertEqual(loaded, 4)
        self.assertEqual(target["GOOGLE_API_KEY"], "quoted-key")
        self.assertEqual(target["TAVILY_API_KEY"], "single-quoted")
        self.assertEqual(target["SEARXNG_URL"], "http://localhost:8888")
        self.assertEqual(target["BRAVE_API_KEY"], "brave-val")
        self.assertEqual(target["JARVIS_PROVIDER"], "ollama")

    def test_from_env_and_args_precedence(self) -> None:
        """Verify CLI flags override environment variables and defaults.

        :return: None.
        :rtype: None

        **Usage example**::

            cfg = JarvisConfig.from_env_and_args(["--provider", "gemini"], env={})
            assert cfg.provider == "gemini"
        """
        env = {
            "JARVIS_PROVIDER": "gemini",
            "JARVIS_GEMINI_MODEL": "gemini-2.5-pro",
            "JARVIS_TEMPERATURE": "0.7",
            "JARVIS_WAKE_WORD": "friday",
            "JARVIS_WAKE_WORD_ENABLED": "true",
            "JARVIS_ACTIVE_WINDOW": "45",
            "JARVIS_WHISPER_MODEL": "small",
            "JARVIS_WHISPER_DEVICE": "cuda",
            "JARVIS_ENABLE_HUD": "true",
            "JARVIS_ENABLE_WATCHDOG": "true",
            "JARVIS_TEXT_ONLY": "false",
            "JARVIS_DB_PATH": "/tmp/env_jarvis.db",
            "JARVIS_NOTES_PATH": "/tmp/env_notes.json",
            "JARVIS_MAX_HISTORY": "50",
            "JARVIS_OLLAMA_REASONING": "false",
        }
        cfg_env = JarvisConfig.from_env_and_args(argv=[], env=env)
        self.assertEqual(cfg_env.provider, "gemini")
        self.assertEqual(cfg_env.active_model(), "gemini-2.5-pro")
        self.assertAlmostEqual(cfg_env.temperature, 0.7)
        self.assertEqual(cfg_env.wake_word, "friday")
        self.assertIn("friday", cfg_env.wake_words)
        self.assertTrue(cfg_env.wake_word_enabled)
        self.assertEqual(cfg_env.active_window_seconds, 45.0)
        self.assertEqual(cfg_env.whisper_model, "small")
        self.assertEqual(cfg_env.whisper_device, "cuda")
        self.assertEqual(cfg_env.db_path, Path("/tmp/env_jarvis.db"))
        self.assertEqual(cfg_env.notes_path, Path("/tmp/env_notes.json"))
        self.assertEqual(cfg_env.max_history_messages, 50)

        argv = [
            "--provider",
            "ollama",
            "--model",
            "llama3.2:latest",
            "--temperature",
            "0.2",
            "--wake-word",
            "jarvis",
            "--no-wake-word",
            "--active-window",
            "15",
            "--whisper-model",
            "base",
            "--whisper-device",
            "cpu",
            "--no-hud",
            "--no-watchdog",
            "--text-only",
            "--db-path",
            "/tmp/cli.db",
            "--notes-path",
            "/tmp/cli_notes.json",
            "--max-history",
            "12",
            "--reasoning",
        ]
        cfg_cli = JarvisConfig.from_env_and_args(argv=argv, env=env)
        self.assertEqual(cfg_cli.provider, "ollama")
        self.assertEqual(cfg_cli.active_model(), "llama3.2:latest")
        self.assertAlmostEqual(cfg_cli.temperature, 0.2)
        self.assertFalse(cfg_cli.wake_word_enabled)
        self.assertEqual(cfg_cli.active_window_seconds, 15.0)
        self.assertEqual(cfg_cli.whisper_model, "base")
        self.assertEqual(cfg_cli.whisper_device, "cpu")
        self.assertFalse(cfg_cli.enable_hud)
        self.assertFalse(cfg_cli.enable_watchdog)
        self.assertTrue(cfg_cli.text_only)
        self.assertEqual(cfg_cli.db_path, Path("/tmp/cli.db"))
        self.assertEqual(cfg_cli.notes_path, Path("/tmp/cli_notes.json"))
        self.assertEqual(cfg_cli.max_history_messages, 12)
        self.assertTrue(cfg_cli.ollama_reasoning)

        cfg_wake = JarvisConfig.from_env_and_args(argv=["--wake-word-enabled"], env={})
        self.assertTrue(cfg_wake.wake_word_enabled)

    def test_from_env_rejects_invalid_bool(self) -> None:
        """Verify invalid boolean env values raise ValueError explicitly.

        :return: None.
        :rtype: None

        **Usage example**::

            JarvisConfig.from_env_and_args([], env={"JARVIS_TEXT_ONLY": "maybe"})
        """
        with self.assertRaises(ValueError):
            JarvisConfig.from_env_and_args(argv=[], env={"JARVIS_TEXT_ONLY": "maybe"})


class TestMemoryAndHistory(unittest.TestCase):
    """Tests for :class:`jarvis.memory.MemoryStore` and :class:`jarvis.memory.ConversationHistory`.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestMemoryAndHistory)
        unittest.TextTestRunner().run(suite)
    """

    def setUp(self) -> None:
        """Create an isolated temporary directory for SQLite files.

        :return: None.
        :rtype: None

        **Usage example**::

            self.setUp()
        """
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "jarvis.db"

    def tearDown(self) -> None:
        """Clean up temporary SQLite files.

        :return: None.
        :rtype: None

        **Usage example**::

            self.tearDown()
        """
        self._tmpdir.cleanup()

    def test_memory_store_upsert_recall_forget_and_version(self) -> None:
        """Verify case-normalized upsert, recall, forget, summary, and version increments.

        :return: None.
        :rtype: None

        **Usage example**::

            with MemoryStore(self.db_path) as store:
                store.remember("Workspace", "Projects_Dir", "/home/lane/code")
        """
        with MemoryStore(self.db_path) as store:
            self.assertEqual(store.version, 0)
            self.assertEqual(store.get_profile_summary(), "")

            fact1 = store.remember("Workspace", "Projects_Dir", "/home/lane/code")
            self.assertEqual(fact1.category, "workspace")
            self.assertEqual(fact1.key, "projects_dir")
            self.assertEqual(fact1.value, "/home/lane/code")
            self.assertEqual(store.version, 1)

            fact2 = store.remember("workspace", "projects_dir", "/home/lane/projects")
            self.assertEqual(fact2.id, fact1.id)
            self.assertEqual(fact2.value, "/home/lane/projects")
            self.assertEqual(store.version, 2)

            store.remember("identity", "name", "Lane")
            self.assertEqual(store.version, 3)

            recalled = store.recall(query="projects")
            self.assertEqual(len(recalled), 1)
            self.assertEqual(recalled[0].value, "/home/lane/projects")

            all_facts = store.list_all()
            self.assertEqual(len(all_facts), 2)
            self.assertEqual(len(store.list_all(category="WORKSPACE")), 1)

            summary = store.get_profile_summary(max_facts=10)
            self.assertIn("projects_dir", summary)
            self.assertIn("/home/lane/projects", summary)
            self.assertIn("Lane", summary)

            deleted_none = store.forget("nonexistent")
            self.assertEqual(deleted_none, 0)
            self.assertEqual(store.version, 3)

            deleted = store.forget("PROJECTS_DIR", category="WORKSPACE")
            self.assertEqual(deleted, 1)
            self.assertEqual(store.version, 4)

            with self.assertRaises(ValueError):
                store.remember("", "k", "v")
            with self.assertRaises(ValueError):
                store.recall(limit=0)
            with self.assertRaises(ValueError):
                store.forget("   ")

    def test_conversation_history_sliding_window_and_persistence(self) -> None:
        """Verify bounded sliding window, ordering, clear, and SQLite persistence.

        :return: None.
        :rtype: None

        **Usage example**::

            history = ConversationHistory(self.db_path, max_messages=4)
            history.add_turn("hi", "hello")
            history.close()
        """
        history = ConversationHistory(self.db_path, max_messages=4)
        history.add_turn("u1", "a1")
        history.add_turn("u2", "a2")
        history.add_turn("u3", "a3")
        self.assertEqual(len(history), 4)
        msgs = history.get_messages()
        self.assertEqual(
            msgs,
            [
                {"role": "user", "content": "u2"},
                {"role": "assistant", "content": "a2"},
                {"role": "user", "content": "u3"},
                {"role": "assistant", "content": "a3"},
            ],
        )
        history.close()

        reopened = ConversationHistory(self.db_path, max_messages=4)
        self.assertEqual(len(reopened), 4)
        reopened.clear()
        self.assertEqual(len(reopened), 0)
        with self.assertRaises(ValueError):
            reopened.add_turn("", "reply")
        reopened.close()


class TestSchedulerAndWatchdog(unittest.TestCase):
    """Tests for :mod:`jarvis.scheduler` timers, reminders, and hardware watchdog.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSchedulerAndWatchdog)
        unittest.TextTestRunner().run(suite)
    """

    def setUp(self) -> None:
        """Create an isolated temporary directory for scheduler SQLite database.

        :return: None.
        :rtype: None

        **Usage example**::

            self.setUp()
        """
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "scheduler.db"

    def tearDown(self) -> None:
        """Clean up temporary scheduler SQLite files.

        :return: None.
        :rtype: None

        **Usage example**::

            self.tearDown()
        """
        self._tmpdir.cleanup()

    def test_parse_reminder_time_variants_and_rejections(self) -> None:
        """Verify valid time inputs parse accurately and invalid inputs raise ValueError.

        :return: None.
        :rtype: None

        **Usage example**::

            ts = parse_reminder_time("+10m", now=1_700_000_000.0)
            assert ts == 1_700_000_600.0
        """
        base_dt = datetime(2026, 6, 15, 14, 0, 0).astimezone()
        base_ts = base_dt.timestamp()

        self.assertAlmostEqual(parse_reminder_time(base_ts + 30.0, now=base_ts), base_ts + 30.0)
        self.assertAlmostEqual(parse_reminder_time(base_dt, now=base_ts), base_ts)
        self.assertAlmostEqual(parse_reminder_time("+10m", now=base_ts), base_ts + 600.0)
        self.assertAlmostEqual(parse_reminder_time("dans 5 minutes", now=base_ts), base_ts + 300.0)
        self.assertAlmostEqual(parse_reminder_time("in 2 hours", now=base_ts), base_ts + 7200.0)

        iso_target = datetime(2026, 6, 15, 16, 30, 0, tzinfo=timezone.utc)
        self.assertAlmostEqual(
            parse_reminder_time("2026-06-15T16:30:00Z", now=base_ts),
            iso_target.timestamp(),
        )

        later_today = parse_reminder_time("15:30", now=base_dt)
        self.assertAlmostEqual(later_today, base_ts + 5400.0)

        tomorrow = parse_reminder_time("13:00", now=base_dt)
        self.assertAlmostEqual(tomorrow, base_ts + 23 * 3600.0)

        for bad in (float("nan"), float("inf"), float("-inf"), True, False, -10.0, "", "nonsense", "-5m"):
            with self.assertRaises(ValueError):
                parse_reminder_time(bad, now=base_ts)

    def test_scheduler_timer_reminder_trigger_and_cancel(self) -> None:
        """Verify timer firing, reminder cancellation, and neutral structured payloads.

        :return: None.
        :rtype: None

        **Usage example**::

            with JarvisScheduler(self.db_path) as sched:
                sched.add_timer(0.1, label="tea")
        """
        fired = threading.Event()
        received: list[tuple[str, str]] = []

        def on_trigger(title: str, message: str) -> None:
            """Collect triggered payloads for assertion.

            :param title: Event title.
            :type title: str
            :param message: Event payload message.
            :type message: str
            :return: None.
            :rtype: None

            **Usage example**::

                on_trigger("tea", "timer_elapsed label=tea duration_seconds=0.05")
            """
            received.append((title, message))
            fired.set()

        with JarvisScheduler(self.db_path) as sched:
            sched.set_on_trigger(on_trigger)
            sched.start()

            future_item = sched.add_reminder("Standup meeting", "+1h", title="standup")
            self.assertEqual(future_item.kind, "reminder")
            self.assertTrue(sched.cancel(future_item.id))
            self.assertFalse(sched.cancel(future_item.id))

            timer_item = sched.add_timer(0.05, label="tea")
            self.assertEqual(timer_item.kind, "timer")
            self.assertTrue(fired.wait(timeout=2.0))

            self.assertEqual(len(received), 1)
            title, payload = received[0]
            self.assertEqual(title, "tea")
            self.assertIn("timer_elapsed", payload)
            self.assertNotIn("Monsieur", payload)
            self.assertEqual(sched.list_items(include_completed=False), [])

            with self.assertRaises(ValueError):
                sched.add_timer(True, label="bad")
            with self.assertRaises(ValueError):
                sched.add_timer(0.0, label="zero")

    def test_watchdog_alerts_and_cooldown_suppression(self) -> None:
        """Verify neutral structured watchdog tuples, cooldown suppression, and enable toggle.

        :return: None.
        :rtype: None

        **Usage example**::

            wd = SystemWatchdog(battery_reader=lambda: (14.0, False))
            alerts = wd.check_once(now=1000.0)
            assert ("battery_low", "battery=14% discharging") in alerts
        """
        emitted_cb: list[tuple[str, str]] = []
        thresholds = WatchdogThresholds(
            battery_low_percent=20.0,
            ram_high_percent=92.0,
            gpu_temp_high_c=85.0,
            cooldown_seconds=900.0,
        )
        wd = SystemWatchdog(
            thresholds=thresholds,
            battery_reader=lambda: (14.0, False),
            ram_reader=lambda: 95.0,
            gpu_temp_reader=lambda: 90.0,
        )
        wd.set_on_alert(lambda key, msg: emitted_cb.append((key, msg)))

        first = wd.check_once(now=1000.0)
        self.assertEqual(
            first,
            [
                ("battery_low", "battery=14% discharging"),
                ("ram_high", "ram=95%"),
                ("gpu_hot", "gpu_temp=90C"),
            ],
        )
        self.assertEqual(len(emitted_cb), 3)

        # Within cooldown window: suppressed
        self.assertEqual(wd.check_once(now=1500.0), [])

        # After cooldown expires: emitted again
        again = wd.check_once(now=1901.0)
        self.assertEqual(len(again), 3)

        # Disabled watchdog produces nothing
        wd.set_enabled(False)
        self.assertFalse(wd.enabled)
        self.assertEqual(wd.check_once(now=5000.0), [])

        # Plugged-in battery does not alert
        wd_plugged = SystemWatchdog(
            thresholds=thresholds,
            battery_reader=lambda: (10.0, True),
            ram_reader=lambda: 40.0,
            gpu_temp_reader=lambda: 50.0,
        )
        self.assertEqual(wd_plugged.check_once(now=1000.0), [])

        wd_bg = SystemWatchdog(
            thresholds=thresholds,
            poll_interval=0.05,
            battery_reader=lambda: None,
            ram_reader=lambda: 10.0,
            gpu_temp_reader=lambda: None,
        )
        wd_bg.start()
        wd_bg.stop()


class TestBrainAndModelManager(unittest.TestCase):
    """Tests for :mod:`jarvis.brain` providers, prompt, cleaning, model manager, and brain.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestBrainAndModelManager)
        unittest.TextTestRunner().run(suite)
    """

    def setUp(self) -> None:
        """Create an isolated temporary SQLite path for memory-backed brain tests.

        :return: None.
        :rtype: None

        **Usage example**::

            self.setUp()
        """
        self._tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmpdir.name) / "brain.db"

    def tearDown(self) -> None:
        """Clean up temporary database files.

        :return: None.
        :rtype: None

        **Usage example**::

            self.tearDown()
        """
        self._tmpdir.cleanup()

    def test_extract_message_text_and_clean_response(self) -> None:
        """Verify block extraction, markdown/think stripping, snake_case preservation, and filler removal.

        :return: None.
        :rtype: None

        **Usage example**::

            assert clean_response("**OK** `/home/u/my_app`") == "OK /home/u/my_app"
        """
        blocks = [
            {"type": "thinking", "thinking": "hidden"},
            {"type": "text", "text": "Bonjour"},
            {"type": "text", "text": "Le projet est pret."},
        ]
        self.assertEqual(extract_message_text(blocks), "Bonjour\nLe projet est pret.")
        self.assertEqual(extract_message_text(None), "")

        raw = (
            "<think>internal reasoning</think>\n"
            "## Rapport\n"
            "- **Projet** cree dans `/home/lane/my_workspace/my_project_v2` avec _succes_.\n"
            "Voir [la doc](https://example.com).\n"
            "```python\nprint('ignore')\n```\n"
            "Que puis-je faire d'autre pour vous ?"
        )
        cleaned = clean_response(raw)
        self.assertNotIn("internal reasoning", cleaned)
        self.assertNotIn("print('ignore')", cleaned)
        self.assertNotIn("Que puis-je faire", cleaned)
        self.assertIn("/home/lane/my_workspace/my_project_v2", cleaned)
        self.assertIn("succes", cleaned)
        self.assertIn("la doc", cleaned)
        self.assertNotIn("https://example.com", cleaned)

        # Standalone filler question without preceding real answer is preserved
        solo = "Voulez-vous que je cree le dossier dans votre espace habituel ?"
        self.assertEqual(clean_response(solo), solo)

        # Filler preceded by real answer is stripped
        with_answer = "Le dossier est cree. Puis-je vous aider avec autre chose ?"
        self.assertEqual(clean_response(with_answer), "Le dossier est cree.")

    def test_build_system_prompt_contains_context_and_rules(self) -> None:
        """Verify system prompt injects host context, memory, workspace rule, and honesty rule.

        :return: None.
        :rtype: None

        **Usage example**::

            prompt = build_system_prompt("- [workspace] projects_dir: /tmp/proj")
            assert "/tmp/proj" in prompt
        """
        fixed_now = datetime(2026, 12, 23, 9, 15, 0, tzinfo=timezone.utc)
        prompt = build_system_prompt(
            memory_summary="- [workspace] projects_dir: /home/lane/dev",
            now=fixed_now,
        )
        self.assertIn(str(Path.home()), prompt)
        self.assertIn(str(Path.cwd()), prompt)
        self.assertIn("2026-12-23", prompt)
        self.assertIn("/home/lane/dev", prompt)
        self.assertIn("projects_dir", prompt)
        self.assertIn("personal_memory", prompt)
        self.assertIn("Monsieur", prompt)

    def test_create_llm_and_model_listing(self) -> None:
        """Verify provider factory, missing Gemini API key error, and Ollama listing.

        :return: None.
        :rtype: None

        **Usage example**::

            models = list_gemini_models()
            assert "gemini-2.5-flash" in models
        """
        self.assertEqual(tuple(list_gemini_models()), DEFAULT_GEMINI_MODELS)

        with patch("langchain_ollama.ChatOllama") as mock_ollama:
            mock_ollama.return_value = MagicMock(name="ollama_instance")
            llm = create_llm("ollama", "ornith:9b", temperature=0.3, num_ctx=8192, reasoning=True)
            self.assertIs(llm, mock_ollama.return_value)
            mock_ollama.assert_called_once_with(
                model="ornith:9b",
                temperature=0.3,
                num_ctx=8192,
                reasoning=True,
            )

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMProviderError):
                create_llm("gemini", "gemini-2.5-flash")

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            with patch("langchain_google_genai.ChatGoogleGenerativeAI") as mock_gemini:
                mock_gemini.return_value = MagicMock(name="gemini_instance")
                llm = create_llm("gemini", "gemini-2.5-flash", temperature=0.5)
                self.assertIs(llm, mock_gemini.return_value)
                mock_gemini.assert_called_once_with(
                    model="gemini-2.5-flash",
                    temperature=0.5,
                    google_api_key="test-key",
                )

        with self.assertRaises(LLMProviderError):
            create_llm("invalid_provider", "m")

        mock_resp = MagicMock()
        mock_resp.json.return_value = {"models": [{"name": "ornith:9b"}, {"name": "qwen3:8b"}]}
        with patch("jarvis.brain.requests.get", return_value=mock_resp):
            self.assertEqual(list_ollama_models("http://127.0.0.1:11434"), ["ornith:9b", "qwen3:8b"])

        with patch("jarvis.brain.requests.get", side_effect=requests.ConnectionError("down")):
            with self.assertRaises(LLMProviderError):
                list_ollama_models("http://127.0.0.1:11434")

    def test_create_llm_supports_claude_openai_and_compatible_providers(self) -> None:
        """Verify create_llm supports Claude, OpenAI/ChatGPT, and OpenAI-compatible APIs via env keys.

        :return: None.
        :rtype: None

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-test"}, clear=True):
            with patch("langchain_anthropic.ChatAnthropic") as mock_claude:
                mock_claude.return_value = MagicMock(name="claude_instance")
                llm = create_llm("anthropic", "claude-sonnet-4-5", temperature=0.3)
                self.assertIs(llm, mock_claude.return_value)
                mock_claude.assert_called_once_with(
                    model="claude-sonnet-4-5",
                    temperature=0.3,
                    api_key="sk-ant-test",
                )

        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(LLMProviderError):
                create_llm("claude", "claude-sonnet-4-5")

        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": "sk-openai-test", "OPENAI_BASE_URL": "https://custom.api/v1"},
            clear=True,
        ):
            with patch("langchain_openai.ChatOpenAI") as mock_openai:
                mock_openai.return_value = MagicMock(name="openai_instance")
                llm = create_llm("chatgpt", "gpt-4o", temperature=0.5)
                self.assertIs(llm, mock_openai.return_value)
                mock_openai.assert_called_once_with(
                    model="gpt-4o",
                    temperature=0.5,
                    api_key="sk-openai-test",
                    base_url="https://custom.api/v1",
                )

        with patch.dict(os.environ, {"GROQ_API_KEY": "gsk-test"}, clear=True):
            with patch("langchain_openai.ChatOpenAI") as mock_openai:
                mock_openai.return_value = MagicMock(name="groq_instance")
                llm = create_llm("groq", "llama-3.3-70b-versatile", temperature=0.2)
                self.assertIs(llm, mock_openai.return_value)
                mock_openai.assert_called_once_with(
                    model="llama-3.3-70b-versatile",
                    temperature=0.2,
                    api_key="gsk-test",
                    base_url="https://api.groq.com/openai/v1",
                )

        mgr = ModelManager(provider="ollama", llm_factory=lambda **kw: kw)
        self.assertEqual(mgr.switch(provider="chatgpt"), ("openai", "gpt-4o-mini"))
        self.assertEqual(mgr.switch(provider="anthropic"), ("claude", "claude-sonnet-4-5"))

    def test_model_manager_lazy_and_transactional_switch(self) -> None:
        """Verify lazy loading and full rollback when switch fails.

        :return: None.
        :rtype: None

        **Usage example**::

            mgr = ModelManager(llm_factory=lambda **kw: kw)
            assert mgr.status()["loaded"] is False
        """
        calls: list[dict[str, object]] = []

        def fake_factory(
            provider: str,
            model: str,
            temperature: float,
            num_ctx: int,
            reasoning: bool,
        ) -> object:
            """Fake LLM factory failing on a sentinel model name.

            :param provider: Provider name.
            :type provider: str
            :param model: Model identifier.
            :type model: str
            :param temperature: Sampling temperature.
            :type temperature: float
            :param num_ctx: Context length.
            :type num_ctx: int
            :param reasoning: Reasoning toggle.
            :type reasoning: bool
            :return: Fake LLM object.
            :rtype: object

            **Usage example**::

                fake_factory("ollama", "ornith:9b", 0.4, 16384, False)
            """
            calls.append({"provider": provider, "model": model, "temperature": temperature})
            if model == "broken":
                raise LLMProviderError("cannot load broken model")
            return SimpleNamespace(provider=provider, model=model, temperature=temperature)

        mgr = ModelManager(provider="ollama", model="ornith:9b", llm_factory=fake_factory)
        self.assertEqual(mgr.version, 0)
        self.assertFalse(mgr.status()["loaded"])
        self.assertEqual(len(calls), 0)

        llm = mgr.get_llm()
        self.assertEqual(llm.model, "ornith:9b")
        self.assertTrue(mgr.status()["loaded"])

        with self.assertRaises(LLMProviderError):
            mgr.switch(provider="gemini", model="broken", temperature=0.9)

        # State completely unchanged after failed switch
        self.assertEqual(mgr.provider, "ollama")
        self.assertEqual(mgr.model, "ornith:9b")
        self.assertAlmostEqual(mgr.temperature, 0.4)
        self.assertEqual(mgr.version, 0)

        new_provider, new_model = mgr.switch(provider="gemini", model="gemini-2.5-pro", temperature=0.6)
        self.assertEqual((new_provider, new_model), ("gemini", "gemini-2.5-pro"))
        self.assertEqual(mgr.version, 1)
        self.assertEqual(mgr.status()["model"], "gemini-2.5-pro")

    def test_jarvis_brain_rebuild_ask_verbalize_and_reset(self) -> None:
        """Verify lazy rebuild on version changes, ask cleaning, thread reset, and dynamic verbalize.

        :return: None.
        :rtype: None

        **Usage example**::

            brain.verbalize("startup_ready")
        """
        build_count = 0
        seen_threads: list[str] = []
        seen_callbacks: list[object] = []

        class FakeLLM:
            """Minimal fake LLM supporting invoke for verbalize testing.

            **Usage example**::

                llm = FakeLLM("ornith:9b")
                llm.invoke([])
            """

            def __init__(self, model_name: str) -> None:
                """Store fake model identifier.

                :param model_name: Model name.
                :type model_name: str
                :return: None.
                :rtype: None

                **Usage example**::

                    FakeLLM("ornith:9b")
                """
                self.model_name = model_name

            def invoke(self, messages: list[object]) -> SimpleNamespace:
                """Return a fake spoken response referencing the event context.

                :param messages: Prompt messages.
                :type messages: list[object]
                :return: Object with content attribute.
                :rtype: SimpleNamespace

                **Usage example**::

                    FakeLLM("m").invoke([SimpleNamespace(content="event")])
                """
                last = getattr(messages[-1], "content", str(messages[-1]))
                return SimpleNamespace(content=f"<think>plan</think>**Pret.** Event: {last}")

        def fake_agent_builder(**kwargs: object) -> object:
            """Build a fake compiled agent recording rebuilds and thread IDs.

            :param kwargs: Agent builder keyword arguments.
            :type kwargs: object
            :return: Fake agent object.
            :rtype: object

            **Usage example**::

                agent = fake_agent_builder(model=None, tools=[], system_prompt="", checkpointer=None)
            """
            nonlocal build_count
            build_count += 1
            prompt = str(kwargs["system_prompt"])

            class FakeAgent:
                """Minimal fake LangGraph agent.

                **Usage example**::

                    agent.invoke({"messages": []}, config={"configurable": {"thread_id": "t1"}})
                """

                def invoke(self, payload: dict[str, object], config: dict[str, object]) -> dict[str, object]:
                    """Return a fake assistant message response.

                    :param payload: Input state payload.
                    :type payload: dict[str, object]
                    :param config: Runtime configuration dictionary.
                    :type config: dict[str, object]
                    :return: Output state containing assistant message.
                    :rtype: dict[str, object]

                    **Usage example**::

                        agent.invoke({"messages": []}, config={"configurable": {"thread_id": "t"}})
                    """
                    seen_threads.append(str(config["configurable"]["thread_id"]))
                    if "callbacks" in config:
                        seen_callbacks.extend(config["callbacks"])
                    has_mem = "projects_dir" in prompt
                    return {
                        "messages": [
                            SimpleNamespace(
                                content=(
                                    f"<think>step</think>Resultat pret (mem={has_mem}). "
                                    "Souhaitez-vous que je fasse autre chose ?"
                                )
                            )
                        ]
                    }

            return FakeAgent()

        with MemoryStore(self.db_path) as store:
            mgr = ModelManager(
                provider="ollama",
                model="ornith:9b",
                llm_factory=lambda provider, model, temperature, num_ctx, reasoning: FakeLLM(model),
            )
            brain = JarvisBrain(model_manager=mgr, memory_store=store, agent_builder=fake_agent_builder)

            self.assertEqual(build_count, 0)
            reply1 = brain.ask("Bonjour", callbacks=["cb1"])
            self.assertEqual(reply1, "Resultat pret (mem=True).")
            self.assertEqual(seen_callbacks, ["cb1"])
            self.assertEqual(build_count, 1)

            # Same versions -> no rebuild
            brain.ask("Encore")
            self.assertEqual(build_count, 1)

            # Memory mutation -> rebuilds automatically
            store.remember("workspace", "projects_dir", "/home/lane/code")
            brain.ask("Ou sont mes projets ?")
            self.assertEqual(build_count, 2)

            # Model switch -> rebuilds automatically
            mgr.switch(provider="ollama", model="qwen3:8b")
            brain.ask("Check")
            self.assertEqual(build_count, 3)

            # Thread reset changes thread_id
            t_before = seen_threads[-1]
            brain.reset_thread()
            brain.ask("New session")
            self.assertNotEqual(t_before, seen_threads[-1])

            # Dynamic LLM verbalization (no hardcoded strings)
            spoken = brain.verbalize("battery_low: battery=14% discharging")
            self.assertIn("Pret.", spoken)
            self.assertIn("battery_low", spoken)
            self.assertNotIn("<think>", spoken)

            with self.assertRaises(ValueError):
                brain.ask("   ")
            with self.assertRaises(ValueError):
                brain.verbalize("   ")

    def test_jarvis_brain_recovers_from_recursion_limit_and_empty_reply(self) -> None:
        """Verify recursion limit recovery, empty-reply fallback, and oversized checkpoint rotation.

        :return: None.
        :rtype: None

        **Usage example**::

            # Executed via unittest runner
            pass
        """
        from langgraph.errors import GraphRecursionError

        seen_configs: list[dict[str, object]] = []

        class FakeLLM:
            """Minimal fake LLM for recovery synthesis testing.

            **Usage example**::

                llm = FakeLLM()
                llm.invoke([])
            """

            def invoke(self, messages: list[object]) -> SimpleNamespace:
                """Return a concise recovery response.

                :param messages: Prompt messages.
                :type messages: list[object]
                :return: Fake LLM response.
                :rtype: SimpleNamespace

                **Usage example**::

                    FakeLLM().invoke([])
                """
                return SimpleNamespace(content="Synthese de recuperation terminee.")

        mode = {"behavior": "recursion"}

        def fake_agent_builder(
            model: object,
            tools: list[object],
            system_prompt: str,
            checkpointer: object,
        ) -> object:
            """Build a fake agent simulating recursion limit, empty reply, and oversized context.

            :param model: Fake LLM instance.
            :type model: object
            :param tools: Tool list.
            :type tools: list[object]
            :param system_prompt: System prompt text.
            :type system_prompt: str
            :param checkpointer: LangGraph checkpointer.
            :type checkpointer: object
            :return: Fake compiled agent.
            :rtype: object

            **Usage example**::

                # Passed as agent_builder to JarvisBrain
                pass
            """

            class FakeAgent:
                """Fake agent returning configurable failure scenarios.

                **Usage example**::

                    # Invoked by JarvisBrain.ask()
                    pass
                """

                def invoke(self, payload: dict[str, object], config: dict[str, object]) -> dict[str, object]:
                    """Simulate GraphRecursionError, empty content, or oversized checkpoint.

                    :param payload: Input payload.
                    :type payload: dict[str, object]
                    :param config: Execution config.
                    :type config: dict[str, object]
                    :return: Fake output messages.
                    :rtype: dict[str, object]

                    **Usage example**::

                        # Invoked by JarvisBrain.ask()
                        pass
                    """
                    seen_configs.append(dict(config))
                    if mode["behavior"] == "recursion":
                        raise GraphRecursionError("Recursion limit reached")
                    if mode["behavior"] == "empty":
                        return {"messages": [SimpleNamespace(content="")]}
                    return {
                        "messages": [
                            SimpleNamespace(content="x" * 40000),
                            SimpleNamespace(content="Reponse apres recherche dense."),
                        ]
                    }

            return FakeAgent()

        with MemoryStore(self.db_path) as store:
            mgr = ModelManager(
                provider="ollama",
                model="ornith:9b",
                llm_factory=lambda **kw: FakeLLM(),
            )
            brain = JarvisBrain(
                model_manager=mgr,
                memory_store=store,
                agent_builder=fake_agent_builder,
                recursion_limit=14,
            )

            # 1. Recursion limit triggers graceful recovery and rotates thread
            tid1 = brain._thread_id
            reply_rec = brain.ask("Cherche tout sur le web et cree le projet")
            self.assertEqual(seen_configs[-1].get("recursion_limit"), 14)
            self.assertIn("Synthese de recuperation", reply_rec)
            self.assertNotEqual(brain._thread_id, tid1)

            # 2. Empty assistant reply triggers fallback synthesis and rotates thread
            mode["behavior"] = "empty"
            tid2 = brain._thread_id
            reply_empty = brain.ask("Continue le projet")
            self.assertIn("Synthese de recuperation", reply_empty)
            self.assertNotEqual(brain._thread_id, tid2)

            # 3. Oversized checkpoint rotates thread automatically to prevent num_ctx overflow
            mode["behavior"] = "oversized"
            tid3 = brain._thread_id
            reply_big = brain.ask("Resume")
            self.assertEqual(reply_big, "Reponse apres recherche dense.")
            self.assertNotEqual(brain._thread_id, tid3)


if __name__ == "__main__":
    unittest.main()
