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
- **🛠️ Extensible Tool System**: Modular LangChain tools (`@tool`) enabling system interaction, time checking, and custom automation.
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
│   │   ├── __init__.py          # Package exports (SpeechToTextToSpeech, Hologram)
│   │   ├── main.py              # STT (Vosk + Whisper), TTS (Piper) & SpeechToTextToSpeech
│   │   ├── hologram.py          # PySide6 Iron Man Holographic HUD overlay
│   │   └── model/               # Offline acoustic models (Vosk & Piper ONNX)
│   │       ├── piper/           # Piper ONNX voices & configs
│   │       └── vosk-model-.../  # Vosk acoustic speech model
│   └── tools/
│       ├── __init__.py
│       └── main.py              # Extensible LangChain tool definitions (e.g. current_time)
├── docker-compose.yml           # Optional vLLM / Ollama container orchestration
├── requirements.txt             # Pinned project dependencies
└── README.md
```

---

## ⚙️ Tech Stack

- **Core**: Python 3.11+ / Python 3.14
- **Intelligence**: LangChain Core & Agents, Ollama / vLLM
- **Speech-to-Text (STT)**: OpenAI Whisper (`medium` on CPU) + Vosk (offline streaming)
- **Text-to-Speech (TTS)**: Piper TTS (ONNX runtime) + SoundDevice + SoundFile
- **Visual Interface**: PySide6 (Qt) Holographic HUD with real-time audio reactivity
- **Tools & Automation**: LangChain Tool decorators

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

### 2. Installation

Clone the repository and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Launching JARVIS

Start the full assistant (HUD + Voice + Agent):
```bash
./bin/run
```

Or run automated tests to verify model loading and lifecycle:
```bash
./bin/test
```

---

## 🗣️ Interaction

- **Voice Input**: Speak naturally into your microphone. Words stream live on screen in real time, followed by Whisper high-accuracy transcription when you stop speaking.
- **Keyboard Input**: Type directly in the terminal at any prompt if you prefer text input over voice.
- **Exit**: Say or type `exit`, `quit`, `stop`, or `arret` to safely shut down JARVIS.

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
