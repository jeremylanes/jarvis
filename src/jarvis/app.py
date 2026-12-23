"""Main J.A.R.V.I.S. operating system orchestrator and CLI entrypoint.

Wires configuration, SQLite personal memory, bounded conversation history,
background scheduler, proactive hardware watchdog, transactional LLM model
manager, unified 13-tool Stark OS toolkit, LangGraph brain, offline voice
engine, and 4-state optical-bloom holographic HUD.

**Usage example**::

    from jarvis.app import JarvisOS
    from jarvis.config import JarvisConfig

    app = JarvisOS(JarvisConfig(text_only=True, enable_hud=False))
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from jarvis.brain import (
    JarvisBrain,
    LLMProviderError,
    ModelManager,
    has_provider_key,
    list_ollama_models,
    list_provider_models,
)
from jarvis.config import JarvisConfig
from jarvis.hologram import JarvisHologram
from jarvis.memory import ConversationHistory, MemoryStore
from jarvis.scheduler import JarvisScheduler, SystemWatchdog
from jarvis.tools import TurnBudget, create_jarvis_tools
from jarvis.voice import HologramToolCallback, VoiceEngine

logger = logging.getLogger(__name__)


def _send_desktop_notification(title: str, body: str) -> None:
    """Send a non-blocking Linux desktop notification via ``notify-send``.

    :param title: Notification title.
    :type title: str
    :param body: Notification body text.
    :type body: str

    **Usage example**::

        _send_desktop_notification("J.A.R.V.I.S.", "Timer completed")
    """
    binary = shutil.which("notify-send")
    if not binary:
        return
    try:
        subprocess.run(
            [binary, title, body],
            check=False,
            timeout=3,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        logger.debug("Desktop notification failed: %s", exc)


class JarvisOS:
    """Top-level J.A.R.V.I.S. personal operating system coordinator.

    Coordinates voice/text interaction, holographic HUD state transitions,
    slash commands, dynamic LLM verbalization of system events, and background
    scheduler/watchdog lifecycles without any hardcoded spoken phrases.

    :param config: Validated runtime configuration.
    :type config: JarvisConfig
    :param memory_store: Optional injected SQLite memory store.
    :type memory_store: MemoryStore | None
    :param history: Optional injected bounded conversation history.
    :type history: ConversationHistory | None
    :param scheduler: Optional injected timer/reminder scheduler.
    :type scheduler: JarvisScheduler | None
    :param watchdog: Optional injected hardware watchdog monitor.
    :type watchdog: SystemWatchdog | None
    :param model_manager: Optional injected LLM model manager.
    :type model_manager: ModelManager | None
    :param brain: Optional injected LangGraph agent brain.
    :type brain: JarvisBrain | None
    :param hologram: Optional injected holographic HUD controller.
    :type hologram: JarvisHologram | None
    :param voice: Optional injected voice engine.
    :type voice: VoiceEngine | None
    :param console: Optional Rich console instance.
    :type console: rich.console.Console | None
    :param input_fn: Optional input callable for text-only interaction.
    :type input_fn: Callable[[str], str] | None

    **Usage example**::

        cfg = JarvisConfig(text_only=True, enable_hud=False)
        app = JarvisOS(cfg)
    """

    def __init__(
        self,
        config: JarvisConfig,
        memory_store: MemoryStore | None = None,
        history: ConversationHistory | None = None,
        scheduler: JarvisScheduler | None = None,
        watchdog: SystemWatchdog | None = None,
        model_manager: ModelManager | None = None,
        brain: JarvisBrain | None = None,
        hologram: JarvisHologram | None = None,
        voice: VoiceEngine | None = None,
        console: Console | None = None,
        input_fn: Callable[[str], str] | None = None,
    ) -> None:
        """Initialize core stores, tools, agent brain, and callbacks.

        :param config: Validated runtime configuration.
        :type config: JarvisConfig
        :param memory_store: Optional injected memory store.
        :type memory_store: MemoryStore | None
        :param history: Optional injected conversation history.
        :type history: ConversationHistory | None
        :param scheduler: Optional injected scheduler.
        :type scheduler: JarvisScheduler | None
        :param watchdog: Optional injected hardware watchdog.
        :type watchdog: SystemWatchdog | None
        :param model_manager: Optional injected LLM model manager.
        :type model_manager: ModelManager | None
        :param brain: Optional injected conversational brain.
        :type brain: JarvisBrain | None
        :param hologram: Optional injected hologram controller.
        :type hologram: JarvisHologram | None
        :param voice: Optional injected voice engine.
        :type voice: VoiceEngine | None
        :param console: Optional Rich console instance.
        :type console: rich.console.Console | None
        :param input_fn: Optional text input callable.
        :type input_fn: Callable[[str], str] | None

        **Usage example**::

            app = JarvisOS(JarvisConfig(text_only=True, enable_hud=False))
        """
        self.config = config
        self.console = console if console is not None else Console()
        self._input_fn = input_fn if input_fn is not None else input

        self.memory_store = (
            memory_store if memory_store is not None else MemoryStore(config.db_path)
        )
        self.history = (
            history
            if history is not None
            else ConversationHistory(config.db_path, max_messages=config.max_history_messages)
        )
        self.scheduler = (
            scheduler if scheduler is not None else JarvisScheduler(config.db_path)
        )
        self.watchdog = (
            watchdog
            if watchdog is not None
            else SystemWatchdog(enabled=config.enable_watchdog)
        )
        self.model_manager = (
            model_manager
            if model_manager is not None
            else ModelManager(
                provider=config.provider,
                model=config.active_model(),
                temperature=config.temperature,
                num_ctx=config.ollama_num_ctx,
                reasoning=config.ollama_reasoning,
            )
        )

        self.turn_budget = TurnBudget(max_web_searches=2, max_webpage_fetches=1)
        self.tools = create_jarvis_tools(
            self.memory_store,
            self.scheduler,
            self.model_manager,
            notes_path=config.notes_path,
            turn_budget=self.turn_budget,
        )
        self.brain = (
            brain
            if brain is not None
            else JarvisBrain(
                model_manager=self.model_manager,
                memory_store=self.memory_store,
                tools=self.tools,
                turn_budget=self.turn_budget,
            )
        )

        self.hologram: JarvisHologram | None = hologram
        self.voice: VoiceEngine | None = voice
        self.callback = HologramToolCallback(hologram=self.hologram, show_progress=True)
        self._shutting_down = False
        self._started = False

        self.scheduler.set_on_trigger(self._handle_scheduler_trigger)
        self.watchdog.set_on_alert(self._handle_watchdog_alert)

    def _set_hud_state(self, state: str) -> None:
        """Safely transition the holographic HUD state when active.

        :param state: Target visual state name.
        :type state: str

        **Usage example**::

            app._set_hud_state("thinking")
        """
        if self.hologram is None:
            return
        try:
            self.hologram.set_state(state)
        except Exception as exc:
            logger.debug("HUD state update failed: %s", exc)

    def _pulse_hud(self, intensity: float = 0.85) -> None:
        """Trigger a visual pulse on the holographic HUD when active.

        :param intensity: Normalized pulse intensity in ``[0.0, 1.0]``.
        :type intensity: float

        **Usage example**::

            app._pulse_hud(0.85)
        """
        if self.hologram is None:
            return
        try:
            self.hologram.pulse(intensity)
        except Exception as exc:
            logger.debug("HUD pulse failed: %s", exc)

    def _deliver_reply(self, text: str) -> None:
        """Speak text via the voice engine or render it on the Rich console.

        :param text: Cleaned response text to deliver.
        :type text: str

        **Usage example**::

            app._deliver_reply("Diagnostics termines.")
        """
        if not text:
            return
        if self.voice is not None:
            self.voice.speak(text, prefix="JARVIS: ")
        else:
            self.console.print(f"[bold cyan]JARVIS:[/bold cyan] {text}")

    def _announce_event(self, event_context: str, desktop_title: str = "") -> str:
        """Dynamically verbalize a system event via the LLM and deliver it.

        :param event_context: Neutral structured event descriptor.
        :type event_context: str
        :param desktop_title: Optional Linux desktop notification title.
        :type desktop_title: str
        :return: Spoken sentence generated by the LLM, or empty string on error.
        :rtype: str

        **Usage example**::

            app._announce_event("system_startup_online")
        """
        self._pulse_hud(0.85)
        try:
            spoken = self.brain.verbalize(event_context)
        except Exception as exc:
            logger.warning("Dynamic event verbalization failed (%s): %s", event_context, exc)
            if desktop_title:
                _send_desktop_notification(desktop_title, event_context)
            return ""

        if desktop_title:
            _send_desktop_notification(desktop_title, spoken or event_context)
        if spoken:
            self._deliver_reply(spoken)
        return spoken

    def _handle_wake_ack(self) -> None:
        """Respond dynamically when the user speaks only the wake phrase.

        **Usage example**::

            app._handle_wake_ack()
        """
        self._announce_event("wake_word_acknowledged")

    def _handle_scheduler_trigger(self, title: str, message: str) -> None:
        """Handle a fired timer or reminder from :class:`JarvisScheduler`.

        :param title: Scheduled item title.
        :type title: str
        :param message: Structured neutral trigger payload.
        :type message: str

        **Usage example**::

            app._handle_scheduler_trigger("tea", "timer_elapsed label=tea duration_seconds=60")
        """
        self._announce_event(
            f"scheduled_trigger title={title} payload={message}",
            desktop_title=f"J.A.R.V.I.S. // {title}",
        )

    def _handle_watchdog_alert(self, alert_key: str, payload: str) -> None:
        """Handle a proactive hardware alert from :class:`SystemWatchdog`.

        :param alert_key: Normalized hardware alert identifier.
        :type alert_key: str
        :param payload: Structured metric threshold payload.
        :type payload: str

        **Usage example**::

            app._handle_watchdog_alert("ram_high", "ram=94%")
        """
        self._announce_event(
            f"hardware_alert kind={alert_key} details={payload}",
            desktop_title=f"J.A.R.V.I.S. // {alert_key}",
        )

    def _render_banner(self) -> None:
        """Display the compact technical Stark OS status banner in the console.

        **Usage example**::

            app._render_banner()
        """
        hud_state = "ON" if self.hologram is not None else "OFF"
        wake_state = "ON" if self.config.wake_word_enabled else "OFF"
        wd_state = "ON" if self.watchdog.enabled else "OFF"
        body = (
            f"Engine: {self.model_manager.provider} ({self.model_manager.model})   "
            f"HUD: {hud_state}   Wake: {wake_state}   Watchdog: {wd_state}   "
            f"Tools: {len(self.tools)}\n"
            "Type /help for commands, or interact naturally."
        )
        self.console.print(
            Panel(body, title="J.A.R.V.I.S. // PERSONAL OPERATING SYSTEM", border_style="cyan")
        )

    def start(self) -> None:
        """Initialize HUD, voice engine, background daemons, and announce startup.

        **Usage example**::

            app.start()
            app.shutdown(announce=False)
        """
        if self._started:
            return
        self._started = True

        if self.config.enable_hud and self.hologram is None:
            try:
                self.hologram = JarvisHologram()
                self.hologram.start()
            except Exception as exc:
                logger.warning("Failed to start holographic HUD: %s", exc)
                self.hologram = None

        self.callback.hologram = self.hologram

        if not self.config.text_only and self.voice is None:
            try:
                self.voice = VoiceEngine.create(
                    hologram=self.hologram,
                    whisper_model_name=self.config.whisper_model,
                    whisper_device=self.config.whisper_device,
                    wake_word_enabled=self.config.wake_word_enabled,
                    wake_words=self.config.wake_words,
                    active_window_seconds=self.config.active_window_seconds,
                )
            except Exception as exc:
                logger.error("Failed to initialize voice engine; falling back to text mode: %s", exc)
                self.voice = None

        if self.voice is not None:
            self.voice.on_wake = self._handle_wake_ack

        self.scheduler.start()
        if self.config.enable_watchdog:
            self.watchdog.start()

        self._render_banner()
        self._announce_event("system_startup_online")

    def handle_slash_command(self, command_line: str) -> bool:
        """Execute an interactive slash command.

        :param command_line: Raw user command starting with ``"/"``.
        :type command_line: str
        :return: ``True`` to keep running, ``False`` to exit cleanly.
        :rtype: bool

        **Usage example**::

            keep_running = app.handle_slash_command("/status")
            assert keep_running is True
        """
        parts = command_line.strip().split()
        if not parts:
            return True
        cmd = parts[0].lower()
        args = parts[1:]

        if cmd in ("/quit", "/exit"):
            return False

        if cmd == "/help":
            table = Table(title="J.A.R.V.I.S. Commands", border_style="cyan")
            table.add_column("Command", style="bold cyan")
            table.add_column("Description")
            rows = [
                ("/help", "Display command reference"),
                ("/status", "Show active engine, HUD, wake-word, watchdog, memory, and timers"),
                (
                    "/provider <name> [model]",
                    "Switch LLM (ollama, gemini, claude, openai, openrouter, groq, mistral, deepseek)",
                ),
                ("/model <name>", "Switch model on the active provider"),
                ("/models", "List installed Ollama models and supported Gemini models"),
                ("/memory [list|forget <key>|clear]", "Inspect or manage persistent memory facts"),
                ("/timers [cancel <id>]", "List or cancel pending timers and reminders"),
                ("/clear", "Reset short-term conversation context and agent thread"),
                ("/wake <on|off>", "Toggle wake-word standby gating"),
                ("/watchdog <on|off>", "Toggle proactive hardware watchdog"),
                ("/quit", "Shut down J.A.R.V.I.S. cleanly"),
            ]
            for name, desc in rows:
                table.add_row(name, desc)
            self.console.print(table)
            return True

        if cmd == "/status":
            status = self.model_manager.status()
            facts_count = len(self.memory_store.list_all())
            timers_count = len(self.scheduler.list_items())
            self.console.print(
                f"Provider: {status['provider']} | Model: {status['model']} | "
                f"HUD: {'ON' if self.hologram is not None else 'OFF'} | "
                f"Wake: {'ON' if self.config.wake_word_enabled else 'OFF'} | "
                f"Watchdog: {'ON' if self.watchdog.enabled else 'OFF'} | "
                f"Memory: {facts_count} | Timers: {timers_count} | "
                f"History: {len(self.history)}"
            )
            return True

        if cmd == "/provider":
            if not args:
                self.console.print(
                    "Usage: /provider <ollama|gemini|claude|openai|openrouter|groq|mistral|deepseek> [model]"
                )
                return True
            target_provider = args[0]
            target_model = args[1] if len(args) > 1 else None
            try:
                provider, model = self.model_manager.switch(
                    provider=target_provider, model=target_model
                )
                self.console.print(f"Active engine switched to {provider}: {model}")
            except LLMProviderError as exc:
                self.console.print(f"[red]Provider switch failed:[/red] {exc}")
            return True

        if cmd == "/model":
            if not args:
                self.console.print("Usage: /model <name>")
                return True
            try:
                provider, model = self.model_manager.switch(model=args[0])
                self.console.print(f"Active model switched to {provider}: {model}")
            except LLMProviderError as exc:
                self.console.print(f"[red]Model switch failed:[/red] {exc}")
            return True

        if cmd == "/models":
            try:
                ollama_models = ", ".join(list_ollama_models()) or "none"
            except LLMProviderError as exc:
                ollama_models = f"unavailable ({exc})"
            self.console.print(f"Ollama [local]: {ollama_models}")
            for prov_name, models in list_provider_models().items():
                key_tag = "key OK" if has_provider_key(prov_name) else "no key"
                self.console.print(f"{prov_name.capitalize()} [{key_tag}]: {', '.join(models)}")
            return True

        if cmd == "/memory":
            sub = args[0].lower() if args else "list"
            if sub == "list":
                facts = self.memory_store.list_all()
                if not facts:
                    self.console.print("Memory store is empty.")
                else:
                    for fact in facts:
                        self.console.print(f"- [{fact.category}] {fact.key}: {fact.value}")
            elif sub == "forget" and len(args) >= 2:
                removed = self.memory_store.forget(args[1])
                self.console.print(f"Removed {removed} memory record(s) for key '{args[1]}'.")
            elif sub == "clear":
                removed = sum(
                    self.memory_store.forget(fact.key, category=fact.category)
                    for fact in self.memory_store.list_all()
                )
                self.console.print(f"Cleared {removed} memory record(s).")
            else:
                self.console.print("Usage: /memory [list|forget <key>|clear]")
            return True

        if cmd == "/timers":
            if len(args) >= 2 and args[0].lower() == "cancel":
                try:
                    item_id = int(args[1])
                except ValueError:
                    self.console.print("Usage: /timers cancel <id>")
                    return True
                cancelled = self.scheduler.cancel(item_id)
                self.console.print(
                    f"Timer #{item_id} cancelled." if cancelled else f"Timer #{item_id} not found."
                )
                return True

            items = self.scheduler.list_items()
            if not items:
                self.console.print("No pending timers or reminders.")
            else:
                for item in items:
                    due = datetime.fromtimestamp(item.trigger_at).strftime("%Y-%m-%d %H:%M:%S")
                    self.console.print(f"- #{item.id} [{item.kind}] {item.title} @ {due}")
            return True

        if cmd == "/clear":
            self.history.clear()
            self.brain.reset_thread()
            self.console.print("Conversation history and active reasoning thread cleared.")
            return True

        if cmd == "/wake":
            if not args or args[0].lower() not in ("on", "off"):
                self.console.print("Usage: /wake <on|off>")
                return True
            enabled = args[0].lower() == "on"
            self.config.wake_word_enabled = enabled
            if self.voice is not None:
                self.voice.set_wake_word_enabled(enabled)
            self.console.print(f"Wake-word mode: {'ON' if enabled else 'OFF'}")
            return True

        if cmd == "/watchdog":
            if not args or args[0].lower() not in ("on", "off"):
                self.console.print("Usage: /watchdog <on|off>")
                return True
            enabled = args[0].lower() == "on"
            self.config.enable_watchdog = enabled
            self.watchdog.set_enabled(enabled)
            if enabled:
                self.watchdog.start()
            self.console.print(f"Hardware watchdog: {'ON' if enabled else 'OFF'}")
            return True

        self.console.print(f"Unknown command: {cmd}. Type /help for available commands.")
        return True

    def handle_turn(self, user_text: str) -> str:
        """Process one user prompt through the brain, HUD, history, and voice output.

        :param user_text: Non-empty user prompt.
        :type user_text: str
        :return: Cleaned assistant reply.
        :rtype: str

        **Usage example**::

            reply = app.handle_turn("Check disk usage")
        """
        prompt = user_text.strip()
        if not prompt:
            return ""

        self.callback.reset()
        self._set_hud_state("thinking")
        try:
            reply = self.brain.ask(prompt, callbacks=[self.callback])
            if reply:
                self.history.add_turn(prompt, reply)
                self._deliver_reply(reply)
            else:
                self.console.print("[yellow]No response returned by model.[/yellow]")
            if self.voice is not None:
                self.voice.refresh_active_window()
            return reply
        except Exception as exc:
            logger.error("Turn execution error: %s", exc)
            self.console.print(f"[red]Error:[/red] {exc}")
            return ""
        finally:
            self._set_hud_state("idle")

    def run(self) -> None:
        """Start subsystems and run the interactive voice/text main loop until exit.

        **Usage example**::

            app = JarvisOS(JarvisConfig(text_only=True, enable_hud=False))
            # app.run()
        """
        try:
            self.start()
            while True:
                try:
                    if self.voice is not None:
                        user_input = self.voice.listen()
                    else:
                        user_input = self._input_fn("\nYou: ")
                except (EOFError, KeyboardInterrupt):
                    break

                cleaned = user_input.strip()
                if not cleaned:
                    continue

                if cleaned.startswith("/"):
                    if not self.handle_slash_command(cleaned):
                        break
                    continue

                self.handle_turn(cleaned)
        finally:
            self.shutdown(announce=True)

    def shutdown(self, announce: bool = True) -> None:
        """Idempotently stop all background subsystems and close database stores.

        :param announce: Whether to verbalize a dynamic shutdown message first.
        :type announce: bool

        **Usage example**::

            app.shutdown(announce=False)
        """
        if self._shutting_down:
            return
        self._shutting_down = True

        if announce:
            self._announce_event("system_shutdown_standby")

        if self.voice is not None:
            try:
                self.voice.interrupt()
            except Exception as exc:
                logger.debug("Voice interrupt on shutdown failed: %s", exc)

        self.watchdog.stop()
        self.scheduler.close()

        if self.hologram is not None:
            try:
                self.hologram.stop()
            except Exception as exc:
                logger.debug("Hologram stop failed: %s", exc)

        self.history.close()
        self.memory_store.close()


def main(argv: Sequence[str] | None = None) -> int:
    """Parse CLI/environment configuration and launch :class:`JarvisOS`.

    :param argv: Optional CLI argument sequence (defaults to ``sys.argv[1:]``).
    :type argv: Sequence[str] | None
    :return: Process exit code (``0`` on clean exit, ``1`` on configuration error).
    :rtype: int

    **Usage example**::

        code = main(["--text-only", "--no-hud"])
    """
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    try:
        config = JarvisConfig.from_env_and_args(argv=argv)
    except (ValueError, SystemExit) as exc:
        if isinstance(exc, SystemExit):
            return int(exc.code) if isinstance(exc.code, int) else 1
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    app = JarvisOS(config=config)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
