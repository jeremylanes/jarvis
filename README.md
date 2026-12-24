# J.A.R.V.I.S.

**Just A Rather Very Intelligent System** — a local-first, voice-native personal AI operating system for Linux.

## Overview

- **Multi-provider brain**: Local **Ollama** (`ornith:9b` by default) with `src/.env`-only switching to **Gemini**, **Claude**, **OpenAI (ChatGPT)**, **OpenRouter**, **Groq**, **Mistral**, **DeepSeek**, or any OpenAI-compatible endpoint.
- **Offline voice pipeline**: **Vosk** streaming STT, CPU **Whisper** refinement, and pipelined **Piper ONNX** TTS with `Ctrl+C` barge-in and optional wake-word standby.
- **Holographic HUD**: Transparent 4-state **PySide6** overlay (`idle`, `listening`, `thinking`, `speaking`) reacting to live audio amplitude.
- **Memory and daemons**: SQLite WAL long-term memory, bounded conversation history, timers/reminders, and a hardware watchdog (battery, RAM, GPU temperature).
- **13 Stark OS tools**: Autonomous local web search (**SearXNG** + headless browser fallback), news, weather, safe AST math, guarded shell, file manager (blocking `.env*` and `~/.ssh`), diagnostics, desktop control, and local screen vision (`qwen3-vl:8b`).

## Requirements

- **Docker Engine** and **Docker Compose** (primary runtime)
- **Linux** (X11 or Wayland with PulseAudio/PipeWire)
- Local [Ollama](https://ollama.com) server and/or an external API key in `src/.env`

## Quick Start

```bash
# 1. Initialize src/.env from src/.env.example and build the Docker image
./bin/build

# 2. Pull default local models (if using Ollama)
ollama pull ornith:9b
ollama pull qwen3-vl:8b

# 3. Launch J.A.R.V.I.S. (starts SearXNG, configures audio and X11)
./bin/run
```

For native host execution (direct access to desktop tools like `vlc`, `spectacle`, or `brightnessctl`), pass `--local`:

```bash
./bin/build --local
./bin/run --local
```

## Scripts (`bin/`)

| Command | Description |
| :--- | :--- |
| `./bin/build` | Sync `src/.env` from `src/.env.example` and build the Docker image (`--local` for host `pyenv`) |
| `./bin/up` | Start background services (`searxng` by default) |
| `./bin/run` | Run J.A.R.V.I.S. interactively in Docker (`--local` for host) |
| `./bin/test` | Run the test suite in Docker (`--full` for acoustic/HUD checks, `--local` for host) |
| `./bin/logs [service]` | Stream Docker Compose logs |
| `./bin/terminal [service]` | Open a shell in a running or ephemeral container (default: `jarvis`) |
| `./bin/down` | Stop and remove Compose containers |

## Configuration and Commands

- **Configuration**: Edit `src/.env` (template: `src/.env.example`) or pass CLI flags (`./bin/run --help`). Precedence: **CLI flags > shell environment > `src/.env` > defaults**.
- **Interactive commands**: Type `/help` at the prompt for `/status`, `/provider`, `/model`, `/models`, `/memory`, `/timers`, `/clear`, `/wake`, `/watchdog`, and `/quit`.

## Contributing

Contributions are welcome. Please read [CONTRIBUTING.md](CONTRIBUTING.md) and [agent.md](agent.md) before opening a pull request.

## License

Released under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE).

## Author

**Jeremy LANE** — [www.jeremy.berlin](https://www.jeremy.berlin)
