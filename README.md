# J.A.R.V.I.S.
**Just A Rather Very Intelligent System**

J.A.R.V.I.S. is a modular, local-first AI voice assistant inspired by Marvel's J.A.R.V.I.S. It delivers real-time voice interactions, conversational reasoning, and extensible tool integration — running entirely offline on your local machine with an Iron Man-style holographic HUD.

---

## 🚀 Key Features

- **🧠 Local LLM & LangChain Agent**: Powered by Ollama (`qwen35-claude-coder:9b`) and LangChain. Features a refined, loyal, and witty Jarvis persona communicating strictly in French with reasoning capabilities.
- **🎙️ Hybrid Speech-to-Text (STT)**:
  - **Zero-latency live preview**: Real-time word streaming to terminal powered by Vosk.
  - **High-accuracy turn transcription**: Automatic refinement using **Whisper** (`medium`) running strictly on CPU to preserve GPU VRAM for the local LLM.
- **🔊 Piper Neural Text-to-Speech (TTS)**: Offline voice synthesis (`fr_FR-upmc-medium.onnx`) with synchronized word-by-word streaming and RMS amplitude tracking.
- **💫 Iron Man Holographic HUD**: Transparent, floating PySide6 / Qt interface featuring rotating HUD rings, particle glows, and real-time audio amplitude reaction.
- **🛠️ Extensible Atomic Tools**: Modular LangChain tools (`@tool`) enabling filesystem searches, directory navigation, file inspection, media playback via VLC, system telemetry, calculations, notes, and real-time news aggregation.
- **⚡ Modern Packaging & Tooling**: Managed with **uv** (`pyproject.toml`, `uv.lock`) and **Commitizen** for conventional commits and automated semantic releases.
- **🔒 100% Private & Local-First**: No data leaves your machine. No telemetry, no external cloud dependencies required.

---

## 🧱 Architecture & Project Structure

```text
jarvis/
├── bin/
│   ├── run                      # Launch the interactive JARVIS voice assistant
│   ├── test                     # Run automated integration & unit tests
│   ├── up                       # Start optional background docker services
│   └── down                     # Stop background docker services
├── src/
│   ├── main.py                  # Agent core: LLM setup, system prompt & main loop
│   ├── speech2text2speech/      # Unified audio processing & visualizer package
│   │   ├── __init__.py          # Package exports (SpeechToTextToSpeech, Hologram, Callback)
│   │   ├── main.py              # STT (Vosk + Whisper), TTS (Piper) & Action Voice Callback
│   │   ├── hologram.py          # PySide6 Iron Man Holographic HUD overlay
│   │   └── model/               # Offline acoustic models (Vosk & Piper ONNX)
│   │       ├── piper/           # Piper ONNX voices & configs
│   │       └── vosk-model-.../  # Vosk acoustic speech model
│   └── tools/
│       ├── __init__.py          # Centralized ALL_TOOLS export
│       └── main.py              # Atomic LangChain tool definitions
├── .cz.yaml                     # Commitizen configuration for releases & changelog
├── docker-compose.yml           # Optional vLLM / Ollama container orchestration
├── pyproject.toml               # Project metadata & uv dependencies
├── uv.lock                      # Exact deterministic dependency lockfile
└── README.md
```

---

## ⚙️ Tech Stack

- **Core**: Python 3.14+
- **Package Manager**: **uv** (`pyproject.toml`, `uv.lock`)
- **Versioning & Releases**: **Commitizen** (`.cz.yaml`) + `git-cliff`
- **Intelligence**: LangChain Core & Agents, Ollama / vLLM
- **Speech-to-Text (STT)**: OpenAI Whisper (`medium` on CPU) + Vosk (offline streaming)
- **Text-to-Speech (TTS)**: Piper TTS (ONNX runtime) + SoundDevice + SoundFile
- **Visual Interface**: PySide6 (Qt) Holographic HUD with real-time audio reactivity
- **Tools & Automation**: LangChain `@tool` decorators

---

## 📦 Quick Start

### 1. Prerequisites

Ensure you have system audio libraries installed (PortAudio / ALSA):
```bash
# Ubuntu / Debian
sudo apt-get install -y portaudio19-dev libasound2-dev
```

Ensure **Ollama** is running locally with your desired model:
```bash
ollama run rafw007/qwen35-claude-coder:9b
```

Ensure **uv** is installed:
```bash
# Install uv (if not already installed)
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Installation

Clone the repository and synchronize the environment:
```bash
uv sync
source .venv/bin/activate
```

### 3. Launching JARVIS

Start the full assistant (HUD + Voice + Agent):
```bash
./bin/run
```

Or run automated tests to verify model loading, tools, and audio lifecycle:
```bash
./bin/test
```

---

## 🗣️ Interaction

- **Voice Input**: Speak naturally into your microphone. Words stream live on screen in real time, followed by Whisper high-accuracy transcription when you stop speaking.
- **Keyboard Input**: Type directly in the terminal at any prompt if you prefer text input over voice.
- **Real-Time Voice Narration**: JARVIS announces his actions verbally as he executes tools (e.g. searching files, starting VLC playback, checking system metrics).
- **Exit**: Say or type `exit`, `quit`, `stop`, or `arret` to safely shut down JARVIS.

---

## 🛠️ Development & Releases

This project uses [Commitizen](https://commitizen-tools.github.io/commitizen/) for conventional commit standards and automated version bumping:

```bash
# Make conventional commits
cz commit

# Bump version and generate changelog
cz bump
```

---

## 🧩 Programmatic Usage

You can import and use the unified voice engine in your own scripts:

```python
from speech2text2speech import SpeechToTextToSpeech, JarvisHologram

# Initialize HUD and voice engine
hologram = JarvisHologram()
hologram.start()

voice_engine = SpeechToTextToSpeech.create(hologram=hologram)

# Listen to user turn
user_text = voice_engine.listen()
print(f"User said: {user_text}")

# Synthesize speech
voice_engine.speak("À vos ordres, Monsieur.", prefix="JARVIS: ")

hologram.stop()
```

---

## 📄 License

GPLv3 — Open, share, modify, and contribute.
*Just don't build Ultron.*

---

## 🦾 Author

**Jeremy LANE**
Focus: efficiency, minimalism, robustness, and local-first AI architectures.
🔗 [www.jeremy.berlin](https://www.jeremy.berlin)
