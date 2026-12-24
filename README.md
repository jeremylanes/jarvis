# J.A.R.V.I.S.

**Just A Rather Very Intelligent System** — a local-first, voice-native personal AI operating system for Linux.

## What It Is

J.A.R.V.I.S. combines offline voice interaction, multi-provider reasoning, persistent memory, proactive monitoring, desktop and vision automation, and a transparent holographic HUD in one modular Python package.

## Key Capabilities

- **Multi-provider reasoning**: Runs locally with **Ollama** and switches via `src/.env` to **Gemini**, **Claude**, **OpenAI (ChatGPT)**, **OpenRouter**, **Groq**, **Mistral**, **DeepSeek**, or any OpenAI-compatible endpoint.
- **Offline voice pipeline**: **Vosk** streaming STT, CPU **Whisper** refinement, and pipelined **Piper ONNX** TTS with barge-in interruption and optional wake-word standby.
- **Holographic HUD**: Transparent 4-state **PySide6** overlay (`idle`, `listening`, `thinking`, `speaking`) reacting to live audio amplitude.
- **Memory and daemons**: SQLite WAL long-term memory, bounded conversation history, timers/reminders, and a hardware watchdog (battery, RAM, GPU temperature).
- **13 Stark OS tools**: Local **SearXNG** web search with headless browser fallback, news, weather, safe AST math, guarded shell, file manager, diagnostics, desktop control, and local screen vision.

## Security by Design

- Local-first defaults for voice, memory, vision, and inference.
- Strict guards blocking `.env*` and `~/.ssh` access, destructive shell commands, `shell=True`, and `eval()`.
- No hardcoded spoken persona phrases; system events are verbalized dynamically by the active LLM.

## Documentation

- [CONTRIBUTING.md](CONTRIBUTING.md) — Setup, usage, scripts, testing, and contribution workflow.
- [agent.md](agent.md) — Engineering philosophy, Zen of Python, and MCU ethos.
- [CHANGELOG.md](CHANGELOG.md) — Release history.

## License

Released under the **GNU General Public License v3.0 (GPLv3)**. See [LICENSE](LICENSE).

## Author

**Jeremy LANE** — [www.jeremy.berlin](https://www.jeremy.berlin)
