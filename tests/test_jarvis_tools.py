"""Unit tests for the unified 13-tool Stark OS toolkit in ``jarvis.tools``.

Covers all helper functions, security guards, and all 13 LangChain tools with
100% mocked network, subprocess, and hardware probes for fast offline execution.

**Usage example**::

    PYTHONPATH=src python3 -m unittest tests.test_jarvis_tools -v
"""

import os
import subprocess
import tempfile
import unittest
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import requests

from jarvis.tools import (
    analyze_image_with_ollama,
    capture_screen,
    create_jarvis_tools,
    fetch_rss_news,
    is_dangerous_shell_command,
    is_forbidden_path,
    normalize_search_query,
    normalize_text,
    safe_eval_math,
    set_notes_path,
)

EXPECTED_TOOL_NAMES: list[str] = [
    "web_search",
    "fetch_webpage",
    "run_shell",
    "file_manager",
    "system_diagnostics",
    "desktop_control",
    "vision",
    "get_news",
    "get_weather",
    "calculate_and_time",
    "personal_memory",
    "schedule_manager",
    "switch_ai_model",
]


@dataclass(frozen=True)
class FakeMemoryFact:
    """Minimal MemoryFact stand-in mirroring ``MemoryStore`` records.

    :param id: Row identifier.
    :type id: int
    :param category: Fact category.
    :type category: str
    :param key: Fact key.
    :type key: str
    :param value: Fact value.
    :type value: str
    :param created_at: ISO-8601 creation timestamp.
    :type created_at: str
    :param updated_at: ISO-8601 update timestamp.
    :type updated_at: str

    **Usage example**::

        fact = FakeMemoryFact(1, "user", "city", "Kinshasa", "2026-01-01", "2026-01-01")
    """

    id: int
    category: str
    key: str
    value: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class FakeScheduledItem:
    """Minimal ScheduledItem stand-in mirroring ``JarvisScheduler`` records.

    :param id: Item identifier.
    :type id: int
    :param kind: Item kind (``"timer"`` or ``"reminder"``).
    :type kind: str
    :param title: Display title.
    :type title: str
    :param message: Notification message.
    :type message: str
    :param trigger_at: Unix epoch trigger timestamp.
    :type trigger_at: float
    :param created_at: Unix epoch creation timestamp.
    :type created_at: float
    :param status: Lifecycle state.
    :type status: str

    **Usage example**::

        item = FakeScheduledItem(1, "timer", "Tea", "Tea ready", 1700000060.0, 1700000000.0)
    """

    id: int
    kind: str
    title: str
    message: str
    trigger_at: float
    created_at: float
    status: str = "pending"


def _make_response(text: str = "", status_code: int = 200, json_data: object = None) -> MagicMock:
    """Create a mocked ``requests.Response`` object.

    :param text: Response text payload.
    :type text: str
    :param status_code: HTTP status code.
    :type status_code: int
    :param json_data: Optional decoded JSON payload.
    :type json_data: object
    :return: Configured mock HTTP response.
    :rtype: MagicMock

    **Usage example**::

        resp = _make_response("ok", 200)
    """
    resp = MagicMock()
    resp.status_code = status_code
    resp.text = text
    resp.content = text.encode("utf-8")
    if json_data is not None:
        resp.json.return_value = json_data
    if status_code >= 400:
        err = requests.HTTPError(f"HTTP {status_code}", response=resp)
        resp.raise_for_status.side_effect = err
    else:
        resp.raise_for_status.return_value = None
    return resp


class TestHelpers(unittest.TestCase):
    """Test standalone helper functions in ``jarvis.tools``.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestHelpers)
    """

    def test_normalize_text(self) -> None:
        """Verify accent stripping, lowercasing, and whitespace collapsing.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_normalize_text()
        """
        self.assertEqual(normalize_text("  Été   à  Kinshasa!  "), "ete a kinshasa!")
        self.assertEqual(normalize_text(""), "")

    def test_normalize_search_query_expands_shorthand(self) -> None:
        """Verify French shorthand expansion preserves word boundaries.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_normalize_search_query_expands_shorthand()
        """
        self.assertEqual(normalize_search_query("météo kin"), "météo Kinshasa")
        self.assertEqual(normalize_search_query("actu rdc"), "actu RDC Congo Kinshasa")
        self.assertEqual(normalize_search_query("vols buja"), "vols Bujumbura Burundi")
        self.assertEqual(normalize_search_query("thinking about bujumbura"), "thinking about bujumbura")

    def test_safe_eval_math_valid_expressions(self) -> None:
        """Verify AST math evaluation supports arithmetic, functions, and constants.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_safe_eval_math_valid_expressions()
        """
        self.assertEqual(safe_eval_math("2 + 3 * 4"), 14)
        self.assertEqual(safe_eval_math("2 ** 10"), 1024)
        self.assertEqual(safe_eval_math("factorial(5)"), 120)
        self.assertAlmostEqual(float(safe_eval_math("sqrt(144) + pi")), 12.0 + 3.14159265, places=5)
        self.assertEqual(safe_eval_math("-10 // 3"), -4)

    def test_safe_eval_math_rejects_unsafe_and_bounds(self) -> None:
        """Verify AST evaluator blocks bools, oversized input, unsafe nodes, and overflow bounds.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_safe_eval_math_rejects_unsafe_and_bounds()
        """
        bad_expressions = [
            "",
            "   ",
            "1+" * 300,
            "True + 1",
            "False",
            "__import__('os').system('ls')",
            "(lambda x: x)(1)",
            "[x for x in range(5)]",
            "2 ** 1001",
            "pow(2, -1001)",
            "factorial(-1)",
            "factorial(171)",
            "factorial(True)",
            "1 / 0",
        ]
        for expr in bad_expressions:
            with self.subTest(expr=expr[:30]):
                with self.assertRaises(ValueError):
                    safe_eval_math(expr)

    def test_is_dangerous_shell_command(self) -> None:
        """Verify dangerous shell patterns, .env access, and ~/.ssh access are blocked.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_is_dangerous_shell_command()
        """
        dangerous = [
            "rm -rf /",
            "rm -fr /*",
            "mkfs.ext4 /dev/sda1",
            "dd if=/dev/zero of=/dev/sda bs=1M",
            ":(){ :|:& };:",
            "cat .env",
            "grep KEY /app/.env.local",
            "cat prod.env",
            "ls ~/.ssh",
            "cat /home/user/.ssh/id_rsa",
        ]
        for cmd in dangerous:
            with self.subTest(cmd=cmd):
                blocked, reason = is_dangerous_shell_command(cmd)
                self.assertTrue(blocked, f"Expected blocked: {cmd}")
                self.assertTrue(bool(reason))

        safe = ["ls -la /tmp", "echo hello world", "python3 --version", "df -h"]
        for cmd in safe:
            with self.subTest(cmd=cmd):
                blocked, reason = is_dangerous_shell_command(cmd)
                self.assertFalse(blocked, f"Unexpectedly blocked: {cmd} ({reason})")

    def test_is_forbidden_path_including_symlinks(self) -> None:
        """Verify .env variants, ~/.ssh, and symlinks to them are blocked.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_is_forbidden_path_including_symlinks()
        """
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env_file = root / ".env"
            env_file.write_text("SECRET=1", encoding="utf-8")
            link_to_env = root / "innocent.txt"
            link_to_env.symlink_to(env_file)

            ssh_dir = root / ".ssh"
            ssh_dir.mkdir()
            ssh_key = ssh_dir / "id_rsa"
            ssh_key.write_text("KEY", encoding="utf-8")
            link_to_ssh = root / "public.txt"
            link_to_ssh.symlink_to(ssh_key)

            safe_file = root / "readme.txt"
            safe_file.write_text("ok", encoding="utf-8")

            self.assertTrue(is_forbidden_path(root / ".env"))
            self.assertTrue(is_forbidden_path(root / ".env.local"))
            self.assertTrue(is_forbidden_path(root / "prod.env"))
            self.assertTrue(is_forbidden_path(Path("~/.ssh/config")))
            self.assertTrue(is_forbidden_path(link_to_env))
            self.assertTrue(is_forbidden_path(link_to_ssh))
            self.assertFalse(is_forbidden_path(safe_file))

    def test_capture_screen_prefers_spectacle_and_falls_back(self) -> None:
        """Verify capture_screen tool priority and error reporting.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_capture_screen_prefers_spectacle_and_falls_back()
        """
        with tempfile.TemporaryDirectory() as tmp:
            out_path = Path(tmp) / "shot.png"

            def fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
                """Write fake PNG bytes to the target screenshot path.

                :param cmd: Subprocess command list whose final item is the output path.
                :type cmd: list[str]
                :param kwargs: Additional subprocess keyword arguments.
                :type kwargs: object
                :return: Simulated zero-exit subprocess result.
                :rtype: SimpleNamespace

                **Usage example**::

                    res = fake_run(["grim", "/tmp/a.png"])
                """
                Path(cmd[-1]).write_bytes(b"\x89PNG\r\n\x1a\nfake")
                return SimpleNamespace(returncode=0, stdout="", stderr="")

            with (
                patch(
                    "jarvis.tools.shutil.which",
                    side_effect=lambda name: f"/usr/bin/{name}" if name == "spectacle" else None,
                ),
                patch("jarvis.tools.subprocess.run", side_effect=fake_run) as mock_run,
            ):
                saved = capture_screen(out_path)
                self.assertEqual(saved, out_path)
                called_cmd = mock_run.call_args[0][0]
                self.assertEqual(called_cmd[:4], ["spectacle", "-b", "-n", "-o"])

            out_path2 = Path(tmp) / "shot2.png"
            with (
                patch(
                    "jarvis.tools.shutil.which",
                    side_effect=lambda name: f"/usr/bin/{name}" if name == "grim" else None,
                ),
                patch("jarvis.tools.subprocess.run", side_effect=fake_run) as mock_run,
            ):
                saved2 = capture_screen(out_path2)
                self.assertEqual(saved2, out_path2)
                self.assertEqual(mock_run.call_args[0][0][0], "grim")

            with patch("jarvis.tools.shutil.which", return_value=None):
                with self.assertRaises(RuntimeError):
                    capture_screen(Path(tmp) / "fail.png")

    def test_analyze_image_with_ollama(self) -> None:
        """Verify Ollama vision model auto-detection, base64 upload, and think=False.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_analyze_image_with_ollama()
        """
        with tempfile.TemporaryDirectory() as tmp:
            img = Path(tmp) / "screen.png"
            img.write_bytes(b"\x89PNG\r\n\x1a\n1234")

            tags_resp = _make_response(json_data={"models": [{"name": "llama3:8b"}, {"name": "qwen3-vl:8b"}]})
            chat_resp = _make_response(json_data={"message": {"content": "A terminal window is open."}})

            with (
                patch("jarvis.tools.requests.get", return_value=tags_resp),
                patch("jarvis.tools.requests.post", return_value=chat_resp) as mock_post,
            ):
                answer = analyze_image_with_ollama(img, "What is on screen?", base_url="http://localhost:11434")
                self.assertEqual(answer, "A terminal window is open.")
                payload = mock_post.call_args.kwargs["json"]
                self.assertEqual(payload["model"], "qwen3-vl:8b")
                self.assertIs(payload["think"], False)
                self.assertIs(payload["stream"], False)
                self.assertTrue(payload["messages"][0]["images"][0])

            env_img = Path(tmp) / ".env"
            env_img.write_text("SECRET=1", encoding="utf-8")
            with self.assertRaises(PermissionError):
                analyze_image_with_ollama(env_img, "Read it")

            llava_tags = _make_response(json_data={"models": [{"name": "llava:7b"}]})
            with (
                patch("jarvis.tools.requests.get", return_value=llava_tags),
                patch("jarvis.tools.requests.post", return_value=chat_resp) as mock_post2,
            ):
                analyze_image_with_ollama(img, "Inspect", base_url="http://localhost:11434")
                self.assertEqual(mock_post2.call_args.kwargs["json"]["model"], "llava:7b")

            no_vis_tags = _make_response(json_data={"models": [{"name": "llama3:8b"}]})
            with patch("jarvis.tools.requests.get", return_value=no_vis_tags):
                with self.assertRaises(RuntimeError):
                    analyze_image_with_ollama(img, "Inspect", base_url="http://localhost:11434")

    def test_fetch_rss_news(self) -> None:
        """Verify Google News RSS XML parsing and HTML entity unescaping.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_fetch_rss_news()
        """
        rss_xml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<rss><channel>"
            "<item><title>Kinshasa &amp; Goma</title><link>https://example.com/1</link>"
            "<pubDate>Mon, 23 Dec 2026 08:00:00 GMT</pubDate><source>RFI</source></item>"
            "<item><title>Python 3.14</title><link>https://example.com/2</link>"
            "<pubDate>Mon, 23 Dec 2026 07:00:00 GMT</pubDate><source>Tech</source></item>"
            "</channel></rss>"
        )
        with patch("jarvis.tools.requests.get", return_value=_make_response(rss_xml)):
            items = fetch_rss_news("rdc", limit=1)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "Kinshasa & Goma")
        self.assertEqual(items[0]["source"], "RFI")

    def test_set_notes_path_blocks_forbidden(self) -> None:
        """Verify set_notes_path updates valid paths and rejects forbidden paths.

        :return: None
        :rtype: None

        **Usage example**::

            TestHelpers().test_set_notes_path_blocks_forbidden()
        """
        with tempfile.TemporaryDirectory() as tmp:
            valid = Path(tmp) / "notes.json"
            self.assertEqual(set_notes_path(valid), valid)
            with self.assertRaises(PermissionError):
                set_notes_path(Path(tmp) / ".env")


class TestJarvisToolkit(unittest.TestCase):
    """Test the 13 LangChain tools created by ``create_jarvis_tools``.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestJarvisToolkit)
    """

    def setUp(self) -> None:
        """Create isolated temp directory and mock backend dependencies.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
        """
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.notes_file = self.tmp_path / "jarvis_notes.json"
        self.memory_store = MagicMock()
        self.scheduler = MagicMock()
        self.model_manager = MagicMock()
        self.tools = create_jarvis_tools(
            memory_store=self.memory_store,
            scheduler=self.scheduler,
            model_manager=self.model_manager,
            notes_path=self.notes_file,
        )
        self.by_name = {t.name: t for t in self.tools}

    def tearDown(self) -> None:
        """Clean up temporary workspace files.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.tearDown()
        """
        self._tmpdir.cleanup()

    def test_factory_returns_exact_13_tools(self) -> None:
        """Verify create_jarvis_tools returns the exact 13 expected tools.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_factory_returns_exact_13_tools()
        """
        self.assertEqual(len(self.tools), 13)
        self.assertEqual([t.name for t in self.tools], EXPECTED_TOOL_NAMES)

    def test_web_search_ddg_and_news_enrichment(self) -> None:
        """Verify DuckDuckGo HTML parsing, unescaping, kl=fr-fr, and RSS enrichment.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_web_search_ddg_and_news_enrichment()
        """
        ddg_html = (
            '<div class="result">'
            '<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.org%2Fkin">'
            "Kin &amp; News</a>"
            '<a class="result__snippet">Latest update &quot;today&quot;.</a>'
            "</div>"
        )
        rss_items = [
            {"title": "Live Kinshasa", "link": "https://news.example/1", "published": "Today", "source": "AFP"}
        ]

        with (
            patch.dict(os.environ, {"SEARXNG_URL": "off"}, clear=False),
            patch("jarvis.tools.requests.get", return_value=_make_response(ddg_html)) as mock_get,
            patch("jarvis.tools.fetch_rss_news", return_value=rss_items) as mock_rss,
        ):
            output = self.by_name["web_search"].invoke({"query": "actualite kin", "max_results": 3})

        params = mock_get.call_args.kwargs["params"]
        self.assertEqual(params["kl"], "fr-fr")
        self.assertIn("Kinshasa", params["q"])
        mock_rss.assert_called_once()
        self.assertIn("Kin & News", output)
        self.assertIn("https://example.org/kin", output)
        self.assertIn('Latest update "today".', output)
        self.assertIn("Live Kinshasa", output)

    def test_fetch_webpage_validation_and_cleaning(self) -> None:
        """Verify URL scheme validation, HTML stripping, and max_chars truncation.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_fetch_webpage_validation_and_cleaning()
        """
        bad = self.by_name["fetch_webpage"].invoke({"url": "file:///etc/passwd"})
        self.assertIn("http", bad.lower())

        html_doc = (
            "<html><head><title>Stark &amp; Co</title><style>body{color:red}</style></head>"
            "<body><script>alert(1)</script><p>Hello <b>World</b></p></body></html>"
        )
        with (
            patch("jarvis.tools.requests.get", return_value=_make_response(html_doc)),
            patch("jarvis.tools._fetch_dom_with_local_browser", return_value=""),
        ):
            result = self.by_name["fetch_webpage"].invoke({"url": "https://example.com", "max_chars": 500})
        self.assertIn("Stark & Co", result)
        self.assertIn("Hello World", result)
        self.assertNotIn("alert(1)", result)
        self.assertNotIn("color:red", result)

    def test_run_shell_guarded_and_no_shell_true(self) -> None:
        """Verify run_shell uses bash -c without shell=True, blocks danger, and truncates output.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_run_shell_guarded_and_no_shell_true()
        """
        blocked = self.by_name["run_shell"].invoke({"command": "cat .env"})
        self.assertIn("blocked", blocked.lower())

        long_out = "x" * 5000
        proc = SimpleNamespace(returncode=0, stdout=long_out, stderr="warn")
        with patch("jarvis.tools.subprocess.run", return_value=proc) as mock_run:
            res = self.by_name["run_shell"].invoke({"command": "echo hi", "timeout": 10})
        args, kwargs = mock_run.call_args
        self.assertEqual(args[0], ["bash", "-c", "echo hi"])
        self.assertFalse(kwargs.get("shell", False))
        self.assertIn("Exit code: 0", res)
        self.assertIn("truncated", res.lower())
        self.assertIn("warn", res)

        with patch("jarvis.tools.subprocess.run", side_effect=subprocess.TimeoutExpired("bash", 5)):
            timed_out = self.by_name["run_shell"].invoke({"command": "sleep 10", "timeout": 5})
        self.assertIn("timed out", timed_out.lower())

    def test_file_manager_crud_broken_symlink_and_security(self) -> None:
        """Verify file_manager actions, docstring projects_dir warning, broken symlinks, and blocks.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_file_manager_crud_broken_symlink_and_security()
        """
        fm = self.by_name["file_manager"]
        self.assertIn("projects_dir", fm.description)
        self.assertIn("mkdir", fm.description)

        sub = self.tmp_path / "demo_proj"
        self.assertIn("created", fm.invoke({"action": "mkdir", "path": str(sub)}).lower())

        f_path = sub / "hello.txt"
        fm.invoke({"action": "write", "path": str(f_path), "content": "line1\n"})
        fm.invoke({"action": "append", "path": str(f_path), "content": "line2\n"})
        read_res = fm.invoke({"action": "read", "path": str(f_path)})
        self.assertIn("line1", read_res)
        self.assertIn("line2", read_res)

        broken = sub / "broken_link"
        broken.symlink_to(sub / "nonexistent_target")
        listed = fm.invoke({"action": "list", "path": str(sub)})
        self.assertIn("hello.txt", listed)
        self.assertIn("broken_link", listed)

        searched = fm.invoke({"action": "search", "path": str(sub), "query": "hello"})
        self.assertIn("hello.txt", searched)

        refused_env = fm.invoke({"action": "read", "path": str(self.tmp_path / ".env")})
        self.assertIn("refused", refused_env.lower())
        refused_ssh = fm.invoke({"action": "write", "path": "~/.ssh/authorized_keys", "content": "x"})
        self.assertIn("refused", refused_ssh.lower())

    def test_system_diagnostics_with_and_without_gpu(self) -> None:
        """Verify live hardware telemetry formatting with GPU present and absent.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_system_diagnostics_with_and_without_gpu()
        """
        vm = SimpleNamespace(used=8 * 1024**3, total=16 * 1024**3, percent=50.0)
        sw = SimpleNamespace(used=1 * 1024**3, total=4 * 1024**3, percent=25.0)
        dk = SimpleNamespace(used=100 * 1024**3, total=500 * 1024**3, percent=20.0)
        bat = SimpleNamespace(percent=85.0, power_plugged=True)
        net = SimpleNamespace(bytes_sent=50 * 1024**2, bytes_recv=120 * 1024**2)
        ifaces = {"eth0": SimpleNamespace(isup=True), "wlan0": SimpleNamespace(isup=False)}
        gpu_proc = SimpleNamespace(returncode=0, stdout="RTX 4070, 35, 2048, 12288, 52\n", stderr="")

        with (
            patch("jarvis.tools.psutil.cpu_percent", return_value=22.5),
            patch("jarvis.tools.psutil.cpu_count", side_effect=[8, 16]),
            patch("jarvis.tools.psutil.virtual_memory", return_value=vm),
            patch("jarvis.tools.psutil.swap_memory", return_value=sw),
            patch("jarvis.tools.psutil.disk_usage", return_value=dk),
            patch("jarvis.tools.psutil.sensors_battery", return_value=bat),
            patch("jarvis.tools.psutil.net_io_counters", return_value=net),
            patch("jarvis.tools.psutil.net_if_stats", return_value=ifaces),
            patch("jarvis.tools.psutil.boot_time", return_value=1000.0),
            patch("jarvis.tools.time.time", return_value=9000.0),
            patch("jarvis.tools.shutil.which", return_value="/usr/bin/nvidia-smi"),
            patch("jarvis.tools.subprocess.run", return_value=gpu_proc),
        ):
            report = self.by_name["system_diagnostics"].invoke({})

        self.assertIn("22.5%", report)
        self.assertIn("RTX 4070", report)
        self.assertIn("eth0", report)
        self.assertIn("85%", report)

        with (
            patch("jarvis.tools.psutil.cpu_percent", return_value=10.0),
            patch("jarvis.tools.psutil.cpu_count", side_effect=[4, 8]),
            patch("jarvis.tools.psutil.virtual_memory", return_value=vm),
            patch("jarvis.tools.psutil.swap_memory", return_value=sw),
            patch("jarvis.tools.psutil.disk_usage", return_value=dk),
            patch("jarvis.tools.psutil.sensors_battery", return_value=None),
            patch("jarvis.tools.psutil.net_io_counters", return_value=net),
            patch("jarvis.tools.psutil.net_if_stats", return_value=ifaces),
            patch("jarvis.tools.psutil.boot_time", return_value=1000.0),
            patch("jarvis.tools.time.time", return_value=5000.0),
            patch("jarvis.tools.shutil.which", return_value=None),
        ):
            report_no_gpu = self.by_name["system_diagnostics"].invoke({})
        self.assertIn("GPU: N/A", report_no_gpu)

    def test_desktop_control_actions_and_clamping(self) -> None:
        """Verify desktop_control open, play_media, media allowlist, volume, brightness, clipboard, notify, screenshot.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_desktop_control_actions_and_clamping()
        """
        dc = self.by_name["desktop_control"]

        with (
            patch("jarvis.tools.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c == "xdg-open" else None),
            patch("jarvis.tools.subprocess.Popen") as mock_popen,
        ):
            res = dc.invoke({"action": "open", "target": "https://example.com"})
            self.assertIn("opened", res.lower())
            self.assertEqual(mock_popen.call_args[0][0], ["xdg-open", "https://example.com"])

        with (
            patch("jarvis.tools.shutil.which", side_effect=lambda c: f"/usr/bin/{c}" if c == "vlc" else None),
            patch("jarvis.tools.subprocess.Popen") as mock_popen,
        ):
            res = dc.invoke({"action": "play_media", "target": "/tmp/song.mp3"})
            self.assertIn("vlc", res.lower())
            self.assertEqual(mock_popen.call_args[0][0], ["vlc", "/tmp/song.mp3"])

        bad_media = dc.invoke({"action": "media", "target": "rm -rf /"})
        self.assertIn("invalid", bad_media.lower())

        ok_proc = SimpleNamespace(returncode=0, stdout="Playing\n", stderr="")
        with (
            patch(
                "jarvis.tools.shutil.which",
                side_effect=lambda c: "/usr/bin/playerctl" if c == "playerctl" else None,
            ),
            patch("jarvis.tools.subprocess.run", return_value=ok_proc) as mock_run,
        ):
            res = dc.invoke({"action": "media", "target": "status"})
            self.assertIn("Playing", res)
            self.assertEqual(mock_run.call_args[0][0], ["playerctl", "status"])

        empty_ok = SimpleNamespace(returncode=0, stdout="", stderr="")
        with (
            patch("jarvis.tools.shutil.which", side_effect=lambda c: "/usr/bin/pactl" if c == "pactl" else None),
            patch("jarvis.tools.subprocess.run", return_value=empty_ok) as m,
        ):
            res = dc.invoke({"action": "volume", "value": "999"})
            self.assertIn("150%", res)
            self.assertIn("150%", m.call_args[0][0])

        with (
            patch("jarvis.tools.shutil.which", side_effect=lambda c: "/usr/bin/amixer" if c == "amixer" else None),
            patch("jarvis.tools.subprocess.run", return_value=empty_ok) as m_amix,
        ):
            res = dc.invoke({"action": "volume", "value": "45"})
            self.assertIn("45%", res)
            self.assertEqual(m_amix.call_args[0][0], ["amixer", "sset", "Master", "45%"])

        with (
            patch(
                "jarvis.tools.shutil.which",
                side_effect=lambda c: "/usr/bin/brightnessctl" if c == "brightnessctl" else None,
            ),
            patch("jarvis.tools.subprocess.run", return_value=empty_ok) as m,
        ):
            res = dc.invoke({"action": "brightness", "value": "1"})
            self.assertIn("5%", res)
            self.assertIn("5%", m.call_args[0][0])

        with (
            patch(
                "jarvis.tools.shutil.which",
                side_effect=lambda c: "/usr/bin/notify-send" if c == "notify-send" else None,
            ),
            patch("jarvis.tools.subprocess.run", return_value=empty_ok),
        ):
            res = dc.invoke({"action": "notify", "target": "Alert", "value": "Build done"})
            self.assertIn("notification", res.lower())

        clip_ok = SimpleNamespace(returncode=0, stdout="copied text", stderr="")
        with (
            patch(
                "jarvis.tools.shutil.which",
                side_effect=lambda c: f"/usr/bin/{c}" if c in {"wl-paste", "wl-copy"} else None,
            ),
            patch("jarvis.tools.subprocess.run", return_value=clip_ok),
        ):
            self.assertEqual(dc.invoke({"action": "clipboard_read"}), "copied text")
            self.assertIn("copied", dc.invoke({"action": "clipboard_write", "value": "hello"}).lower())

        with (
            patch("jarvis.tools.shutil.which", side_effect=lambda c: "/usr/bin/xclip" if c == "xclip" else None),
            patch("jarvis.tools.subprocess.run", return_value=clip_ok) as m_xclip,
        ):
            self.assertEqual(dc.invoke({"action": "clipboard_read"}), "copied text")
            self.assertEqual(m_xclip.call_args[0][0][0], "xclip")

        with patch("jarvis.tools.capture_screen", return_value=self.tmp_path / "cap.png"):
            res = dc.invoke({"action": "screenshot"})
            self.assertIn("cap.png", res)

    def test_vision_screen_cleanup_and_image_security(self) -> None:
        """Verify vision screen mode deletes temp screenshot and image mode blocks forbidden paths.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_vision_screen_cleanup_and_image_security()
        """
        vis = self.by_name["vision"]
        temp_shot = self.tmp_path / "temp_screen.png"
        temp_shot.write_bytes(b"PNG")

        with (
            patch("jarvis.tools.capture_screen", return_value=temp_shot),
            patch("jarvis.tools.analyze_image_with_ollama", return_value="Code editor visible."),
        ):
            out = vis.invoke({"action": "screen"})
        self.assertEqual(out, "Code editor visible.")
        self.assertFalse(temp_shot.exists())

        temp_shot2 = self.tmp_path / "temp_screen_err.png"
        temp_shot2.write_bytes(b"PNG")
        with (
            patch("jarvis.tools.capture_screen", return_value=temp_shot2),
            patch("jarvis.tools.analyze_image_with_ollama", side_effect=RuntimeError("Ollama down")),
        ):
            out_err = vis.invoke({"action": "screen"})
        self.assertIn("Ollama down", out_err)
        self.assertFalse(temp_shot2.exists())

        refused = vis.invoke({"action": "image", "image_path": str(self.tmp_path / ".env")})
        self.assertIn("refused", refused.lower())

        local_img = self.tmp_path / "diagram.png"
        local_img.write_bytes(b"PNG")
        with patch("jarvis.tools.analyze_image_with_ollama", return_value="Architecture diagram."):
            out_img = vis.invoke({"action": "image", "image_path": str(local_img), "question": "Explain"})
        self.assertEqual(out_img, "Architecture diagram.")

    def test_get_news_world_tech_and_wikipedia_404_fallback(self) -> None:
        """Verify world, tech, and French Wikipedia with 404 opensearch fallback.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_get_news_world_tech_and_wikipedia_404_fallback()
        """
        news = self.by_name["get_news"]
        fake_items = [{"title": "Headline", "link": "https://ex.com", "published": "Now", "source": "Src"}]

        with patch("jarvis.tools.fetch_rss_news", return_value=fake_items) as mock_rss:
            w_out = news.invoke({"category": "world"})
            self.assertIn("Headline", w_out)
            self.assertIn("Congo", mock_rss.call_args[0][0])

            t_out = news.invoke({"category": "tech"})
            self.assertIn("Headline", t_out)
            self.assertIn("Django", mock_rss.call_args[0][0])

        not_found = _make_response("", status_code=404)
        opensearch = _make_response(
            json_data=["Pythn", ["Python (langage)"], [""], ["https://fr.wikipedia.org/wiki/Python"]]
        )
        summary_ok = _make_response(
            json_data={
                "title": "Python (langage)",
                "extract": "Python est un langage de programmation.",
                "content_urls": {"desktop": {"page": "https://fr.wikipedia.org/wiki/Python_(langage)"}},
            }
        )
        with patch("jarvis.tools.requests.get", side_effect=[not_found, opensearch, summary_ok]) as mock_get:
            wiki_out = news.invoke({"category": "wikipedia", "topic": "Pythn"})
        self.assertIn("Python (langage)", wiki_out)
        self.assertIn("langage de programmation", wiki_out)
        first_headers = mock_get.call_args_list[0].kwargs["headers"]
        self.assertIn("User-Agent", first_headers)

    def test_get_weather_auto_location_never_hardcodes_paris(self) -> None:
        """Verify empty city uses wttr.in auto-location and never hardcodes Paris.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_get_weather_auto_location_never_hardcodes_paris()
        """
        weather = self.by_name["get_weather"]
        with patch("jarvis.tools.requests.get", return_value=_make_response("Kinshasa: Ensoleille, +29C")) as mock_get:
            out = weather.invoke({"city": ""})
        called_url = mock_get.call_args[0][0]
        self.assertTrue(called_url.startswith("https://wttr.in/?"))
        self.assertNotIn("Paris", called_url)
        self.assertIn("lang=fr", called_url)
        self.assertIn("Kinshasa", out)

        with patch("jarvis.tools.requests.get", return_value=_make_response("Bujumbura: Nuageux, +26C")) as mock_get:
            out2 = weather.invoke({"city": "Bujumbura"})
        self.assertIn("https://wttr.in/Bujumbura?", mock_get.call_args[0][0])
        self.assertIn("Bujumbura", out2)

    def test_calculate_and_time(self) -> None:
        """Verify calculate_and_time returns ISO datetime on empty input and evaluates math otherwise.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_calculate_and_time()
        """
        calc = self.by_name["calculate_and_time"]
        now_str = calc.invoke({"expression": ""})
        self.assertIn("T", now_str)
        self.assertIn(str(datetime.now().year), now_str)

        math_str = calc.invoke({"expression": "sqrt(81) * 5"})
        self.assertIn("45", math_str)

        err_str = calc.invoke({"expression": "import os"})
        self.assertIn("error", err_str.lower())

    def test_personal_memory_facts_and_notes(self) -> None:
        """Verify personal_memory formats MemoryFact cleanly and persists notes.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_personal_memory_facts_and_notes()
        """
        pm = self.by_name["personal_memory"]
        fact = FakeMemoryFact(1, "user", "projects_dir", "/home/lane/code", "2026-01-01", "2026-01-01")
        self.memory_store.remember.return_value = fact
        self.memory_store.recall.return_value = [fact]
        self.memory_store.list_all.return_value = [fact]
        self.memory_store.forget.return_value = 1

        r_out = pm.invoke({"action": "remember", "category": "user", "key": "projects_dir", "value": "/home/lane/code"})
        self.assertIn("projects_dir", r_out)
        self.assertNotIn("FakeMemoryFact(", r_out)

        rec_out = pm.invoke({"action": "recall", "query": "projects"})
        self.assertIn("[user] projects_dir: /home/lane/code", rec_out)
        self.assertNotIn("FakeMemoryFact(", rec_out)

        list_out = pm.invoke({"action": "list"})
        self.assertIn("[user] projects_dir: /home/lane/code", list_out)

        f_out = pm.invoke({"action": "forget", "key": "projects_dir"})
        self.assertIn("1", f_out)

        add_out = pm.invoke({"action": "note_add", "value": "Review PR"})
        self.assertIn("Review PR", add_out)
        notes_list = pm.invoke({"action": "note_list"})
        self.assertIn("1.", notes_list)
        self.assertIn("Review PR", notes_list)
        del_out = pm.invoke({"action": "note_delete", "value": "1"})
        self.assertIn("Review PR", del_out)
        pm.invoke({"action": "note_add", "value": "Temp"})
        clear_out = pm.invoke({"action": "note_clear"})
        self.assertIn("cleared", clear_out.lower())
        self.assertNotIn("Mr.", clear_out)

    def test_schedule_manager_formats_items_cleanly(self) -> None:
        """Verify schedule_manager actions format ScheduledItem with human-readable datetimes.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_schedule_manager_formats_items_cleanly()
        """
        sm = self.by_name["schedule_manager"]
        item = FakeScheduledItem(7, "reminder", "Meeting", "Call team", 1766480400.0, 1766476800.0, "pending")
        self.scheduler.add_timer.return_value = item
        self.scheduler.add_reminder.return_value = item
        self.scheduler.list_items.return_value = [item]
        self.scheduler.cancel.return_value = True

        t_out = sm.invoke({"action": "set_timer", "when": "300", "message": "Coffee"})
        self.assertIn("300", t_out)
        self.scheduler.add_timer.assert_called_once_with(300.0, label="Coffee")

        r_out = sm.invoke({"action": "set_reminder", "when": "18:30", "message": "Call team"})
        self.assertIn("Call team", r_out)
        self.scheduler.add_reminder.assert_called_once_with(message="Call team", when="18:30")

        l_out = sm.invoke({"action": "list"})
        expected_date = datetime.fromtimestamp(1766480400.0).strftime("%Y-%m-%d %H:%M:%S")
        self.assertIn(expected_date, l_out)
        self.assertNotIn("FakeScheduledItem(", l_out)
        self.assertIn("Call team", l_out)

        c_out = sm.invoke({"action": "cancel", "item_id": 7})
        self.assertIn("#7", c_out)

    def test_switch_ai_model(self) -> None:
        """Verify transactional model switching and explicit error reporting.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_switch_ai_model()
        """
        sw = self.by_name["switch_ai_model"]
        self.model_manager.switch.return_value = ("gemini", "gemini-2.5-flash")
        ok = sw.invoke({"provider": "gemini", "model": "gemini-2.5-flash"})
        self.assertIn("gemini", ok)
        self.assertIn("gemini-2.5-flash", ok)

        self.model_manager.switch.side_effect = RuntimeError("Missing API key")
        err = sw.invoke({"provider": "gemini"})
        self.assertIn("Missing API key", err)

    def test_qa_regressions_real_scheduler_memory_and_shell_metachars(self) -> None:
        """Verify real scheduler reminders, scoped memory forget, and metacharacter shell guards.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_qa_regressions_real_scheduler_memory_and_shell_metachars()
        """
        from jarvis.memory import MemoryStore
        from jarvis.scheduler import JarvisScheduler

        for cmd in (
            "echo $(cat .env)",
            "cat .env*",
            "cat {.env,foo}",
            "ls $(echo ~/.ssh)",
            "ls ~/.ssh*",
        ):
            blocked, _ = is_dangerous_shell_command(cmd)
            self.assertTrue(blocked, f"Expected shell command to be blocked: {cmd}")

        with MemoryStore(":memory:") as store, JarvisScheduler(":memory:") as sched:
            real_tools = {t.name: t for t in create_jarvis_tools(store, sched, self.model_manager)}
            rem_out = real_tools["schedule_manager"].invoke(
                {"action": "set_reminder", "when": "+10m", "message": "Deploy check"}
            )
            self.assertIn("Deploy check", rem_out)
            self.assertEqual(len(sched.list_items()), 1)

            store.remember("identity", "name", "Lane")
            store.remember("general", "name", "Temp")
            real_tools["personal_memory"].invoke(
                {"action": "forget", "key": "name", "category": "general"}
            )
            remaining = store.list_all()
            self.assertEqual(len(remaining), 1)
            self.assertEqual(remaining[0].category, "identity")
            self.assertEqual(remaining[0].value, "Lane")

    def test_turn_budget_caps_runaway_web_search_and_fetch_loops(self) -> None:
        """Verify TurnBudget caps web_search and fetch_webpage per turn and resets cleanly.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_turn_budget_caps_runaway_web_search_and_fetch_loops()
        """
        from jarvis.tools import TurnBudget

        budget = TurnBudget(max_web_searches=2, max_webpage_fetches=1)
        scoped = {
            t.name: t
            for t in create_jarvis_tools(
                self.memory_store,
                self.scheduler,
                self.model_manager,
                turn_budget=budget,
            )
        }
        ws = scoped["web_search"]
        fw = scoped["fetch_webpage"]

        fake_html = (
            '<html><head><title>Doc</title></head><body>'
            '<a class="result__a" href="https://example.com">Iron Man specs</a>'
            '</body></html>'
        )
        with (
            patch.dict(os.environ, {"SEARXNG_URL": "off"}, clear=True),
            patch("jarvis.tools.requests.get", return_value=_make_response(fake_html)) as mock_get,
            patch("jarvis.tools._fetch_dom_with_local_browser", return_value=""),
        ):
            ws.invoke({"query": "iron man 1"})
            ws.invoke({"query": "iron man 2"})
            capped_ws = ws.invoke({"query": "iron man 3"})
            self.assertIn("budget", capped_ws.lower())
            self.assertEqual(mock_get.call_count, 2)

            fw.invoke({"url": "https://example.com/1"})
            capped_fw = fw.invoke({"url": "https://example.com/2"})
            self.assertIn("budget", capped_fw.lower())
            self.assertEqual(mock_get.call_count, 3)

            budget.reset()
            ws.invoke({"query": "iron man after reset"})
            self.assertEqual(mock_get.call_count, 4)

    def test_web_search_multi_backend_cascade_and_ddg_202_fallback(self) -> None:
        """Verify autonomous local SearXNG default, DDG 202 fallback, and headless browser fetch.

        :return: None
        :rtype: None

        **Usage example**::

            case = TestJarvisToolkit()
            case.setUp()
            case.test_web_search_multi_backend_cascade_and_ddg_202_fallback()
        """
        ws = self.by_name["web_search"]
        fw = self.by_name["fetch_webpage"]

        # 1. Auto-detects local SearXNG at http://127.0.0.1:8888 with ZERO env vars or API keys
        searx_resp = _make_response(
            json_data={
                "results": [
                    {
                        "title": "RwandAir Kinshasa-Kigali",
                        "url": "https://rwandair.example/fih-kgl",
                        "content": "Direct flights from 387 EUR.",
                    }
                ]
            }
        )
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("jarvis.tools.requests.get", return_value=searx_resp) as mock_get,
        ):
            out = ws.invoke({"query": "vol kinshasa kigali"})
        self.assertIn("RwandAir Kinshasa-Kigali", out)
        self.assertIn("http://127.0.0.1:8888/search", mock_get.call_args[0][0])

        # 2. When local SearXNG is down and DDG returns 202, falls back to RSS and hints ./bin/up
        ddg_202 = _make_response("bot challenge", status_code=202)
        ia_empty = _make_response(json_data={"AbstractText": "", "RelatedTopics": []})
        fake_news = [{"title": "RwandAir FIH-KGL", "link": "https://news.example", "published": "Now", "source": "RFI"}]
        with (
            patch.dict(os.environ, {}, clear=True),
            patch(
                "jarvis.tools.requests.get",
                side_effect=[requests.ConnectionError("refused"), ddg_202, ia_empty],
            ),
            patch("jarvis.tools.fetch_rss_news", return_value=fake_news),
        ):
            out = ws.invoke({"query": "vol kinshasa kigali"})
        self.assertIn("RwandAir FIH-KGL", out)
        self.assertIn("./bin/up", out)

        # 3. fetch_webpage falls back to local headless browser for JS-only SPA shells
        js_shell = _make_response("<html><body>Please enable JavaScript to view this page.</body></html>")
        rendered_html = (
            "<html><head><title>Flights FIH-KGL</title></head>"
            "<body><p>RwandAir direct flight 425 EUR departing Kinshasa to Kigali.</p></body></html>"
        )
        rendered_proc = subprocess.CompletedProcess(["google-chrome"], 0, stdout=rendered_html, stderr="")
        with (
            patch("jarvis.tools.requests.get", return_value=js_shell),
            patch(
                "jarvis.tools.shutil.which",
                side_effect=lambda b: "/usr/bin/google-chrome" if b == "google-chrome" else None,
            ),
            patch("jarvis.tools._run_subprocess_safe", return_value=(rendered_proc, "")),
        ):
            page_out = fw.invoke({"url": "https://flights.example/fih-kgl"})
        self.assertIn("RwandAir direct flight 425 EUR", page_out)


if __name__ == "__main__":
    unittest.main()
