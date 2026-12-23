# J.A.R.V.I.S.

**Just A Rather Very Intelligent System** — a local-first, voice-native personal AI operating system for Linux.

J.A.R.V.I.S. combines offline speech recognition and neural voice synthesis, multi-provider LangGraph reasoning (local Ollama and external cloud providers), persistent SQLite memory, proactive scheduling and hardware monitoring, desktop and vision automation, and a transparent PySide6 holographic HUD.

---

## Core Capabilities

| Domain | Capabilities |
| :--- | :--- |
| **Reasoning Engine** | Multi-provider LLM backend supporting local **Ollama** (`ornith:9b` by default) and external AI providers (**Google Gemini**, **Anthropic Claude**, **OpenAI ChatGPT**, **OpenRouter**, **Groq**, **Mistral**, **DeepSeek**, or any OpenAI-compatible `OPENAI_BASE_URL`) configured purely via `src/.env`, with live hot-switching, LangGraph checkpoint persistence, automatic context-overflow protection, and per-turn research budgets. |
| **Voice Pipeline** | Hybrid offline STT (real-time **Vosk** streaming + CPU **OpenAI Whisper** refinement to keep GPU VRAM free for LLMs) paired with sentence-pipelined **Piper ONNX** TTS, instant `Ctrl+C` barge-in interruption, anti-echo gating, and optional wake-word standby mode. |
| **Holographic HUD** | Process-isolated transparent **PySide6 / Qt** desktop overlay with additive optical bloom across four live states (`idle`, `listening`, `thinking`, `speaking`), real-time 40 FPS audio RMS reactivity, radial event pulses, and right-click controls. |
| **Memory and Proactive Daemons** | Persistent SQLite WAL fact store that learns user preferences (such as your default projects workspace), bounded conversation history, background countdown timers and natural-language reminders, and a low-overhead hardware watchdog (battery, RAM, and NVIDIA/sensor GPU temperature). |
| **Linux OS Toolkit** | 13 unified tools covering live web search (local SearXNG + DuckDuckGo + Google News RSS), webpage extraction, curated tech/world news, auto-geolocated weather, safe AST math, guarded bash execution, file management, full hardware diagnostics, desktop/media/clipboard control, and local multimodal screen vision (`qwen3-vl:8b`). |

---

## Security and Privacy

- **Local-first by default**: Speech recognition, voice synthesis, memory storage, vision analysis, and default LLM inference run entirely on your machine.
- **Explicit filesystem and shell boundaries**: Access to `.env` files (`.env`, `.env.*`, `*.env`) and `~/.ssh` is blocked across file operations, shell execution, and vision tools, including symlink traversal and shell metacharacter patterns. Destructive system commands (`rm -rf /`, `mkfs`, raw `dd` writes, fork bombs) are rejected before execution.
- **Safe execution**: All subprocess invocations avoid `shell=True`; mathematical expressions are evaluated through a restricted AST parser without `eval()`.

---

## Requirements

- **Docker Engine** and **Docker Compose** (primary runtime; provides an isolated Python 3.14, Qt/PySide6, audio, and SearXNG stack)
- **OS**: Linux (X11 or Wayland with PulseAudio/PipeWire for microphone, speaker, and holographic HUD)
- **LLM runtime**: Local [Ollama](https://ollama.com) server (recommended models: `ornith:9b` for reasoning, `qwen3-vl:8b` for vision) and/or an external provider API key in `src/.env`
- **Optional for `--local` native mode**: `pyenv` with `pyenv-virtualenv`, `uv`, PortAudio/ALSA headers (`portaudio19-dev`, `libasound2-dev`), and optional desktop utilities (`spectacle` or `grim`, `playerctl`, `brightnessctl`, `wl-clipboard` or `xclip`/`xsel`, `libnotify-bin`, `vlc`)

---

## Quick Start (Docker)

1. Build the J.A.R.V.I.S. container image and initialize `src/.env` from `src/.env.example` (local acoustic models in `src/speech2text2speech/model` and `src/.env` are mounted at runtime, never baked into the image):

```bash
./bin/build
```

2. Pull the default local models in Ollama (if using local inference):

```bash
ollama pull ornith:9b
ollama pull qwen3-vl:8b
```

3. Start background services (local zero-API-key SearXNG web search):

```bash
./bin/up
```

4. Launch J.A.R.V.I.S. (automatically ensures `searxng` is running, configures user-scoped X11 access, forwards audio, and connects directly to host Ollama at `127.0.0.1:11434` via host networking):

```bash
./bin/run
```

---

## Usage

### Docker Workflow (Default)

```bash
# Default full stack (local Ollama + voice + hologram HUD + hardware watchdog)
./bin/run

# Start directly on Google Gemini
./bin/run --provider gemini --model gemini-2.5-flash

# Enable wake-word standby mode ("Jarvis, ...")
./bin/run --wake-word-enabled

# Headless terminal mode (no audio, HUD, or watchdog)
./bin/run --text-only --no-hud --no-watchdog
```

### Native Host Workflow (`--local`)

Docker provides full portability, dependency isolation, and a reproducible Python 3.14 + Qt/audio runtime. When you need direct host desktop integration (screen capture, active window focus, media players, screen brightness, and host clipboard utilities), use `--local` mode:

```bash
# Install system audio and desktop dependencies on Debian/Ubuntu
sudo apt-get install -y \
  portaudio19-dev libasound2-dev \
  playerctl brightnessctl wl-clipboard libnotify-bin

# Bootstrap the local pyenv virtualenv and install dependencies
./bin/build --local

# Run J.A.R.V.I.S. directly on the host
./bin/run --local
```

### Script Reference (`bin/`)

| Script | Description |
| :--- | :--- |
| `./bin/build` | Sync `src/.env` from `src/.env.example`, prepare `~/.jarvis`, and build Docker images. Pass `--local` to bootstrap the host `pyenv` virtualenv instead. |
| `./bin/up` | Start background services (`searxng` by default). Additional arguments are passed directly to `docker compose up`. |
| `./bin/run` | Start `searxng`, configure X11 access, and run interactive J.A.R.V.I.S. in Docker. Pass `--local` to run natively on the host. |
| `./bin/test` | Run the unit test suite inside Docker. Supports `--full` (Whisper CPU, `VoiceEngine`, and offscreen HUD smoke checks) and `--local` (native host execution). |
| `./bin/logs [service]` | Stream Docker Compose logs for all services or a specific service. |
| `./bin/terminal [service]` | Open an interactive `/bin/bash` shell in a running or ephemeral container (defaults to `jarvis`). |
| `./bin/down` | Stop and remove Docker Compose containers. |

### Interactive Commands

Slash commands can be typed at any prompt:

| Command | Description |
| :--- | :--- |
| `/help` | Display the interactive command reference |
| `/status` | Show active provider, model, HUD, wake-word, watchdog, memory, timer, and history status |
| `/provider <name> [model]` | Switch LLM provider live (`ollama`, `gemini`, `claude`, `openai`, `openrouter`, `groq`, `mistral`, `deepseek`) |
| `/model <name>` | Switch model on the active provider |
| `/models` | List installed Ollama models and supported Gemini models |
| `/memory [list\|forget <key>\|clear]` | Inspect or manage persistent long-term facts |
| `/timers [cancel <id>]` | List or cancel pending timers and reminders |
| `/clear` | Reset short-term conversation history and the active reasoning thread |
| `/wake <on\|off>` | Toggle wake-word standby gating |
| `/watchdog <on\|off>` | Toggle proactive hardware threshold monitoring |
| `/quit` | Put J.A.R.V.I.S. into standby and exit cleanly |

---

## Configuration

Configuration follows strict precedence: **CLI flags > shell environment > `src/.env` > built-in defaults**.
See `src/.env.example` for a complete template loaded automatically on startup.

| CLI Flag | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--provider` | `JARVIS_PROVIDER` | `ollama` | Active LLM provider (`ollama`, `gemini`, `claude`, `openai`, `openrouter`, `groq`, `mistral`, `deepseek`, or `auto`) |
| `--model` | `JARVIS_MODEL` | provider default | Model identifier for the active provider (or per-provider `JARVIS_<PROVIDER>_MODEL`) |
| `--temperature` | `JARVIS_TEMPERATURE` | `0.4` | Sampling temperature (`0.0` to `2.0`) |
| `--reasoning` | `JARVIS_OLLAMA_REASONING` | `false` | Enable Ollama native reasoning mode |
| `--wake-word` | `JARVIS_WAKE_WORD` | `jarvis` | Primary wake phrase |
| `--wake-word-enabled` / `--no-wake-word` | `JARVIS_WAKE_WORD_ENABLED` | `false` | Require wake phrase before listening |
| `--active-window` | `JARVIS_ACTIVE_WINDOW` | `30.0` | Follow-up listening window in seconds after waking |
| `--whisper-model` | `JARVIS_WHISPER_MODEL` | `medium` | Whisper STT model size |
| `--whisper-device` | `JARVIS_WHISPER_DEVICE` | `cpu` | Whisper compute device |
| `--no-hud` | `JARVIS_ENABLE_HUD` | `true` | Disable the PySide6 holographic HUD |
| `--no-watchdog` | `JARVIS_ENABLE_WATCHDOG` | `true` | Disable the proactive hardware watchdog |
| `--text-only` | `JARVIS_TEXT_ONLY` | `false` | Run without microphone capture or speech output |
| `--db-path` | `JARVIS_DB_PATH` | `~/.jarvis/jarvis.db` | SQLite database path for memory, history, and schedules |
| `--notes-path` | `JARVIS_NOTES_PATH` | `~/.jarvis/notes.json` | JSON file path for quick notes |
| `--max-history` | `JARVIS_MAX_HISTORY` | `30` | Maximum conversation messages retained |

Local autonomous web search uses the Docker **SearXNG** container started with `./bin/up` (`SEARXNG_URL`, defaults to `http://127.0.0.1:8888` on both host and Docker via `network_mode: host`, zero API keys required) and falls back to local headless Chromium/Chrome rendering for JavaScript-heavy pages.

---

## Testing

Run the isolated offline unit test suite inside Docker (default):

```bash
./bin/test
```

Run the full Docker validation suite including Whisper CPU loading, `VoiceEngine` initialization, and offscreen PySide6 hologram lifecycle checks:

```bash
./bin/test --full
```

Run the unit or full test suite natively on the host:

```bash
./bin/test --local
./bin/test --local --full
```

---

## License

Released under the **GNU General Public License v3.0 (GPLv3)**.

---

## Author

**Jeremy LANE** — [www.jeremy.berlin](https://www.jeremy.berlin)
