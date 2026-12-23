# J.A.R.V.I.S. Agent Charter

Operational doctrine for AI agents and human engineers working in this repository.
This file unites the owner's engineering discipline, the Zen of Python (PEP 20), and the Stark Workshop ethos that gives J.A.R.V.I.S. its soul.

---

## 1. The Soul of the MCU (Stark Workshop Ethos)

J.A.R.V.I.S. is not a generic chatbot wrapped in a terminal. It is a personal operating system forged in the spirit of Tony Stark's workshop:

- **Build real armor, not stage props**: Every capability must execute for real against the host system, live web, local vision, or persistent memory. Never fake telemetry, invent file paths, or pretend an action succeeded.
- **Iterate in clean Marks**: Prefer decisive, cohesive architecture over fragile layers of band-aid fixes. When a subsystem becomes tangled, redesign the Mark cleanly from first principles.
- **Dynamic intelligence over canned scripts**: Never hardcode spoken persona sentences in Python. Greetings, standby messages, wake acknowledgements, reminders, and hardware alerts are verbalized dynamically by the active LLM.
- **Poise, loyalty, and precision**: In French voice and text output, J.A.R.V.I.S. uses formal *"vous"*, addresses the user strictly as *"Monsieur"*, speaks crisply without Markdown clutter, and never appends filler chatbot questions.
- **Local-first sovereignty**: Voice recognition, synthesis, vision, memory, and default reasoning belong on the user's own hardware first, with optional cloud switching (Google Gemini) strictly on demand.
- **The Ultron Rule**: Autonomy never overrides safety or explicit boundaries. Never act silently, never bypass security walls, and never build anything you cannot inspect, trace, and shut down cleanly.

---

## 2. Engineering Philosophy

Every change in this codebase must honor these non-negotiable engineering principles:

1. **Clarity and minimalism above all**: Write the cleanest, shortest code that solves the problem completely. Favor simplicity over cleverness, and avoid unnecessary abstractions.
2. **Strict Test-Driven Development (TDD)**: Always write and run failing tests before implementing any new behavior or bug fix, then write minimal code until the entire suite passes.
3. **Explicit errors, never silence**: Errors must surface clearly and unambiguously. Never use bare `except:` blocks or swallow failures without logging and explicit handling.
4. **One obvious way to do every task**: Reuse existing modules, namespaces, and helpers. Eliminate duplicate wrappers and dead code immediately.
5. **Minimal dependencies**: Use the Python standard library whenever practical. Introduce external packages only when they unlock essential capability, managed strictly via `uv` and `pyproject.toml`.
6. **Traceable, scoped execution**: Only change what was requested. Keep operational scripts exclusively in `bin/` (`bin/run`, `bin/test`, `bin/up`, `bin/down`).
7. **Language discipline**: Write all source code, docstrings, comments, and technical documentation in **English**; communicate explanations to the user in **French**. Never place emojis in code or documentation unless explicitly requested.

---

## 3. The Zen of Python in Practice (PEP 20)

Python is not merely the runtime of this project; it is its design grammar:

- **Explicit is better than implicit**: Validate configuration (`JarvisConfig.validate`), use explicit `is not None` checks instead of truthiness traps on empty collections, and declare explicit types and error conditions.
- **Simple is better than complex; flat is better than nested**: Keep modules focused (`src/jarvis/{config,memory,scheduler,brain,tools,voice,hologram,app}.py`) with direct helper functions rather than deep inheritance hierarchies (composition over inheritance, as in `VoiceEngine`).
- **Readability counts**: Enforce a maximum line length of 120 characters, clean imports, and clear naming.
- **Errors should never pass silently**: Catch specific exceptions (`OSError`, `ValueError`, `requests.RequestException`, `subprocess.SubprocessError`, `GraphRecursionError`) and return structured diagnostics or perform clean recovery.
- **Now is better than never, although never is often better than right now**: Ship working, verified code quickly, but never rush past TDD, security checks, or live verification.
- **Namespaces are one honking great idea**: Keep everything unified under the `jarvis` package and keep tests isolated under `tests/test_jarvis_*.py`.

---

## 4. Non-Negotiable Boundaries and Conventions

### Security Walls
- **Secrets and credentials**: NEVER read, print, modify, or delete `.env` files (`.env`, `.env.*`, `*.env`) or anything under `~/.ssh`.
- **Safe execution**: NEVER use `eval()` or `subprocess` with `shell=True`. Math uses restricted AST evaluation; shell commands run via guarded argument vectors with destructive command and secret-path blocking.
- **Version control**: NEVER execute `git` commands autonomously. Suggest Conventional Commit messages after changes when helpful.

### Documentation Standard
- Document **every** Python module, class, function, and method in **Sphinx format** (`:param:`, `:type:`, `:return:`, `:rtype:`, `:raises:`).
- Include at least one `**Usage example**::` block in every docstring.

### Critical Assets and Verification
- **Preserve offline acoustic models**: Never delete or duplicate `src/speech2text2speech/model/` (Vosk and Piper ONNX binaries); `jarvis.voice.resolve_model_path` resolves them automatically.
- **Prevent local-LLM runaway loops**: Keep `TurnBudget` active for web research tools, cap tool payload sizes, and maintain checkpoint overflow protection in `JarvisBrain`.
- **Verification commands**:
  - Fast isolated unit suite: `./bin/test`
  - Full acoustic and live HUD validation: `./bin/test --full`
  - Launch J.A.R.V.I.S.: `./bin/run`
