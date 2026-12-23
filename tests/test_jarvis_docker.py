"""Unit tests validating the Dockerization stack and ``bin/`` wrapper scripts.

Verifies ``compose/jarvis/`` container artifacts, ``docker-compose.yml``
configuration, ``.dockerignore`` secret protection, and ``bin/`` scripts
without requiring a live Docker daemon.

**Usage example**::

    PYTHONPATH=src python3 -m unittest tests.test_jarvis_docker -v
"""

from __future__ import annotations

import os
import subprocess
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class TestDockerStack(unittest.TestCase):
    """Static verification of Docker, Compose, and ``bin/`` scripts.

    **Usage example**::

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestDockerStack)
        unittest.TextTestRunner().run(suite)
    """

    def test_compose_jarvis_files_and_cpu_torch_build(self) -> None:
        """Verify Dockerfile uses Python 3.14, uv, CPU-only torch, and explicit USER/HOME.

        :return: None.
        :rtype: None

        **Usage example**::

            TestDockerStack().test_compose_jarvis_files_and_cpu_torch_build()
        """
        dockerfile = PROJECT_ROOT / "compose" / "jarvis" / "Dockerfile"
        asound = PROJECT_ROOT / "compose" / "jarvis" / "asound.conf"
        entrypoint = PROJECT_ROOT / "compose" / "jarvis" / "entrypoint"
        start = PROJECT_ROOT / "compose" / "jarvis" / "start"

        for path in (dockerfile, asound, entrypoint, start):
            self.assertTrue(path.is_file(), f"Missing Docker artifact: {path}")

        df_text = dockerfile.read_text(encoding="utf-8")
        self.assertIn("FROM python:3.14-slim-trixie", df_text)
        self.assertIn("--torch-backend=cpu", df_text)
        self.assertIn("--mount=type=cache,target=/root/.cache/uv", df_text)
        self.assertIn('USER="jarvis"', df_text)
        self.assertIn('HOME="/home/jarvis"', df_text)
        self.assertIn("libportaudio2", df_text)
        self.assertIn("libxcb-cursor0", df_text)
        self.assertIn("/etc/asound.conf", df_text)

        asound_text = asound.read_text(encoding="utf-8")
        self.assertIn("pulse", asound_text)

        ep_text = entrypoint.read_text(encoding="utf-8")
        self.assertIn("chmod 0700", ep_text)
        self.assertIn("XDG_RUNTIME_DIR", ep_text)

        self.assertFalse((PROJECT_ROOT / "Dockerfile").exists(), "Stale root Dockerfile should not exist")

    def test_dockerignore_blocks_env_secrets(self) -> None:
        """Verify .dockerignore excludes all .env secret variants while keeping .env.example.

        :return: None.
        :rtype: None

        **Usage example**::

            TestDockerStack().test_dockerignore_blocks_env_secrets()
        """
        text = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
        for pattern in (".env", "**/.env", "**/.env.*", "**/*.env", "!src/.env.example"):
            self.assertIn(pattern, text)

    def test_docker_compose_configuration_and_worktree_safety(self) -> None:
        """Verify docker-compose.yml supports SELinux, audio/X11, and git-claw worktrees.

        :return: None.
        :rtype: None

        **Usage example**::

            TestDockerStack().test_docker_compose_configuration_and_worktree_safety()
        """
        compose_text = (PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("searxng:", compose_text)
        self.assertIn("jarvis:", compose_text)
        self.assertIn("dockerfile: ./compose/jarvis/Dockerfile", compose_text)
        self.assertIn("network_mode: host", compose_text)
        self.assertIn("label:disable", compose_text)
        self.assertIn("group_add:", compose_text)
        self.assertIn("jarvis_whisper_cache:/home/jarvis/.cache/whisper", compose_text)
        self.assertIn("127.0.0.1:8080:8080", compose_text)
        self.assertNotIn("container_name:", compose_text)
        self.assertNotIn(":ro,Z", compose_text)

    def test_bin_scripts_executable_and_valid_bash_syntax(self) -> None:
        """Verify all bin/ scripts and compose entry scripts pass bash -n and are executable.

        :return: None.
        :rtype: None

        **Usage example**::

            TestDockerStack().test_bin_scripts_executable_and_valid_bash_syntax()
        """
        bin_scripts = [
            PROJECT_ROOT / "bin" / name
            for name in ("_common.sh", "build", "up", "down", "run", "test", "logs", "terminal")
        ]
        compose_scripts = [
            PROJECT_ROOT / "compose" / "jarvis" / "entrypoint",
            PROJECT_ROOT / "compose" / "jarvis" / "start",
        ]

        for script in (*bin_scripts, *compose_scripts):
            self.assertTrue(script.is_file(), f"Missing script: {script}")
            proc = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
            self.assertEqual(proc.returncode, 0, f"bash -n failed for {script}: {proc.stderr}")

        for script in bin_scripts[1:]:
            self.assertTrue(os.access(script, os.X_OK), f"Script is not executable: {script}")

        test_text = (PROJECT_ROOT / "bin" / "test").read_text(encoding="utf-8")
        self.assertIn("--no-deps", test_text)
        self.assertIn("--local", test_text)

        run_text = (PROJECT_ROOT / "bin" / "run").read_text(encoding="utf-8")
        self.assertIn("+si:localuser:", run_text)
        self.assertIn("--local", run_text)


if __name__ == "__main__":
    unittest.main()
