# Contributing to J.A.R.V.I.S.

Thank you for contributing to J.A.R.V.I.S. Before submitting changes, please review the engineering philosophy and boundaries in [agent.md](agent.md).

## Requirements

- **Docker Engine** and **Docker Compose** (primary runtime)
- **Linux** (X11 or Wayland with PulseAudio/PipeWire for audio and HUD)
- Local [Ollama](https://ollama.com) server (`ornith:9b` for reasoning, `qwen3-vl:8b` for vision) and/or an external API key in `src/.env`

## Development Setup

### Docker (Recommended)

```bash
./bin/build   # Generates/completes src/.env and builds the Docker image
./bin/up      # Starts background services (local SearXNG)
./bin/run     # Launches J.A.R.V.I.S. interactively
```

### Scripts (`bin/`)

| Command | Description |
| :--- | :--- |
| `./bin/build` | Sync `src/.env` from `src/.env.example` and build the Docker image (`--local` for host `pyenv`) |
| `./bin/up` | Start background services (`searxng` by default) |
| `./bin/run` | Run J.A.R.V.I.S. interactively in Docker (`--local` for host, `--help` for CLI flags) |
| `./bin/test` | Run the test suite in Docker (`--full` for acoustic/HUD checks, `--local` for host) |
| `./bin/logs [service]` | Stream Docker Compose logs |
| `./bin/terminal [service]` | Open a shell in a running or ephemeral container (default: `jarvis`) |
| `./bin/down` | Stop and remove Compose containers |

### Configuration and Interactive Commands

- Edit `src/.env` (template: `src/.env.example`) or pass CLI flags (`./bin/run --help`). Precedence: **CLI flags > shell environment > `src/.env` > defaults**.
- At runtime, type `/help` for `/status`, `/provider`, `/model`, `/models`, `/memory`, `/timers`, `/clear`, `/wake`, `/watchdog`, and `/quit`.

### Local Host Mode (Optional)

For native desktop tool testing (`vlc`, `spectacle`, `brightnessctl`, clipboard):

```bash
sudo apt-get install -y \
  portaudio19-dev libasound2-dev \
  playerctl brightnessctl wl-clipboard libnotify-bin

./bin/build --local
./bin/run --local
```

### Pre-commit Hooks

Install the repository hooks (including Conventional Commit validation):

```bash
pre-commit install
pre-commit install --hook-type commit-msg
```

Configured checks (`.pre-commit-config.yaml`): `isort`, `flake8` (`--max-line-length=120`), `conventional-pre-commit`, YAML/whitespace checks, private key detection, and docstring-first validation.

## Testing

Follow strict Test-Driven Development (TDD): write failing tests first, then implement the minimal change needed to make them pass.

```bash
# Isolated unit tests inside Docker
./bin/test

# Full acoustic (Whisper CPU, Vosk, Piper) and offscreen HUD smoke checks
./bin/test --full

# Native host execution
./bin/test --local
./bin/test --local --full
```

Keep tests isolated within `tests/` (`tests/test_jarvis_*.py`).

## Coding Standards

- **Language**: Write all code, docstrings, comments, and documentation in English. Do not add emojis in code or documentation.
- **Clarity and minimalism**: Favor simple, readable, minimal code with as few dependencies as possible. Manage dependencies via `pyproject.toml` and `uv`.
- **Line length**: Maximum 120 characters per line.
- **Docstrings**: Document every Python module, class, function, and method in Sphinx format (`:param:`, `:type:`, `:return:`, `:rtype:`, `:raises:`) with at least one `**Usage example**::` block.
- **Error handling**: Handle errors explicitly; never use bare `except:` blocks or swallow failures silently.
- **Scripts**: Keep operational scripts in `bin/`.
- **Dynamic persona**: Never hardcode spoken persona sentences in Python; route system events through `JarvisBrain.verbalize()`.

## Security Rules

- Never commit, expose, or log secrets from `.env` files or `~/.ssh`.
- Never use `eval()` or `subprocess` with `shell=True`.
- Preserve path and shell guards in `src/jarvis/tools.py` and secret exclusions in `.dockerignore`.
- Do not delete or duplicate the offline acoustic models under `src/speech2text2speech/model/`.

## Commit Convention

Use [Conventional Commits](https://www.conventionalcommits.org/):

```text
<type>(<scope>): <short imperative summary>
```

Common types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`.

Examples:

- `feat(tools): add RSS feed filter for local news`
- `fix(voice): reset hologram amplitude on speech interrupt`
- `docs(readme): streamline quick start instructions`

## Pull Request Checklist

1. Work on a dedicated branch (or an isolated `git-claw` worktree).
2. Keep changes focused and minimal.
3. Add or update unit tests covering your changes.
4. Ensure `./bin/test` passes cleanly (and `./bin/test --full` when touching voice or HUD).
5. Ensure pre-commit checks (`isort`, `flake8`, `conventional-pre-commit`) pass.
6. Update `README.md` or `src/.env.example` if behavior or configuration changed.
7. Open a clear pull request describing the motivation and verification performed.

## License

By contributing, you agree that your contributions will be licensed under the **GNU General Public License v3.0 (GPLv3)**.
