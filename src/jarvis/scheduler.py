"""Unified SQLite scheduler and proactive hardware watchdog for J.A.R.V.I.S.

Provides persistent timers and reminders via :class:`JarvisScheduler` alongside
low-overhead hardware threshold monitoring via :class:`SystemWatchdog`. Both
emit structured neutral payloads without any hardcoded spoken phrases.

**Usage example**::

    from jarvis.scheduler import JarvisScheduler, SystemWatchdog

    with JarvisScheduler(":memory:") as sched:
        sched.add_timer(60.0, label="focus")
    watchdog = SystemWatchdog()
    alerts = watchdog.check_once()
"""

from __future__ import annotations

import logging
import math
import re
import shutil
import sqlite3
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from types import TracebackType

import psutil

from jarvis.memory import _connect_wal

LOGGER = logging.getLogger(__name__)

_RELATIVE_PATTERN = re.compile(
    r"^(?:\+\s*|(?:in|dans)\s+)(?P<amount>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>s|sec|secs|second|seconds|seconde|secondes|"
    r"m|min|mins|minute|minutes|"
    r"h|hr|hrs|hour|hours|heure|heures|"
    r"d|day|days|jour|jours)$",
    re.IGNORECASE,
)
_CLOCK_PATTERN = re.compile(r"^(?P<hour>\d{1,2}):(?P<minute>\d{2})(?::(?P<second>\d{2}))?$")
_UNIT_SECONDS: dict[str, float] = {
    "s": 1.0,
    "sec": 1.0,
    "secs": 1.0,
    "second": 1.0,
    "seconds": 1.0,
    "seconde": 1.0,
    "secondes": 1.0,
    "m": 60.0,
    "min": 60.0,
    "mins": 60.0,
    "minute": 60.0,
    "minutes": 60.0,
    "h": 3600.0,
    "hr": 3600.0,
    "hrs": 3600.0,
    "hour": 3600.0,
    "hours": 3600.0,
    "heure": 3600.0,
    "heures": 3600.0,
    "d": 86400.0,
    "day": 86400.0,
    "days": 86400.0,
    "jour": 86400.0,
    "jours": 86400.0,
}


@dataclass(frozen=True)
class ScheduledItem:
    """Immutable timer or reminder record stored by :class:`JarvisScheduler`.

    :param id: Primary key identifier.
    :type id: int
    :param kind: Item type (``"timer"`` or ``"reminder"``).
    :type kind: str
    :param title: Short neutral title for the scheduled item.
    :type title: str
    :param message: Structured neutral message payload.
    :type message: str
    :param trigger_at: Scheduled Unix epoch timestamp in seconds.
    :type trigger_at: float
    :param created_at: Creation Unix epoch timestamp in seconds.
    :type created_at: float
    :param status: Lifecycle state (``"pending"``, ``"triggered"``, or ``"cancelled"``).
    :type status: str

    **Usage example**::

        item = ScheduledItem(1, "timer", "tea", "timer_elapsed", 100.0, 50.0)
        assert item.status == "pending"
    """

    id: int
    kind: str
    title: str
    message: str
    trigger_at: float
    created_at: float
    status: str = "pending"


def _resolve_now(now: float | datetime | None) -> tuple[float, datetime]:
    """Resolve an optional reference timestamp into epoch seconds and aware datetime.

    :param now: Optional reference timestamp or datetime.
    :type now: float | datetime | None
    :return: Pair of ``(epoch_seconds, aware_datetime)``.
    :rtype: tuple[float, datetime]
    :raises ValueError: If ``now`` is boolean, non-finite, or negative.

    **Usage example**::

        ts, dt = _resolve_now(1_700_000_000.0)
        assert ts == 1_700_000_000.0
    """
    if now is None:
        dt = datetime.now().astimezone()
        return dt.timestamp(), dt
    if isinstance(now, bool):
        raise ValueError("Reference time 'now' cannot be a boolean")
    if isinstance(now, datetime):
        dt = now if now.tzinfo is not None else now.astimezone()
        ts = dt.timestamp()
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"Invalid reference datetime: {now!r}")
        return ts, dt
    if isinstance(now, (int, float)):
        ts = float(now)
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"Reference timestamp must be finite and non-negative, got {now!r}")
        return ts, datetime.fromtimestamp(ts).astimezone()
    raise ValueError(f"Unsupported reference time type: {type(now).__name__}")


def parse_reminder_time(when: str | int | float | datetime, now: float | datetime | None = None) -> float:
    """Parse flexible reminder time specifications into a Unix epoch timestamp.

    Supports :class:`datetime`, finite non-negative epoch numbers, ISO-8601
    strings, local clock times (``HH:MM`` or ``HH:MM:SS``, rolling over to
    tomorrow when already elapsed), and relative expressions (``+10m``,
    ``dans 5 minutes``, ``in 2 hours``).

    :param when: Target time specification.
    :type when: str | int | float | datetime
    :param now: Optional reference time for relative and clock calculations.
    :type now: float | datetime | None
    :return: Target Unix epoch timestamp in seconds.
    :rtype: float
    :raises ValueError: If ``when`` is boolean, non-finite, negative, or unparseable.

    **Usage example**::

        ts = parse_reminder_time("+10m", now=1_700_000_000.0)
        assert ts == 1_700_000_600.0
    """
    if isinstance(when, bool):
        raise ValueError("Reminder time cannot be a boolean")

    now_ts, now_dt = _resolve_now(now)

    if isinstance(when, datetime):
        dt = when if when.tzinfo is not None else when.astimezone()
        ts = dt.timestamp()
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"Invalid datetime value: {when!r}")
        return ts

    if isinstance(when, (int, float)):
        ts = float(when)
        if not math.isfinite(ts) or ts < 0.0:
            raise ValueError(f"Epoch timestamp must be finite and non-negative, got {when!r}")
        return ts

    if not isinstance(when, str):
        raise ValueError(f"Unsupported reminder time type: {type(when).__name__}")

    raw = when.strip()
    if not raw:
        raise ValueError("Reminder time string must be non-empty")

    rel_match = _RELATIVE_PATTERN.match(raw)
    if rel_match:
        amount = float(rel_match.group("amount"))
        if not math.isfinite(amount) or amount <= 0.0:
            raise ValueError(f"Relative duration must be positive, got {when!r}")
        unit_seconds = _UNIT_SECONDS[rel_match.group("unit").lower()]
        return now_ts + amount * unit_seconds

    clock_match = _CLOCK_PATTERN.match(raw)
    if clock_match:
        hour = int(clock_match.group("hour"))
        minute = int(clock_match.group("minute"))
        second = int(clock_match.group("second") or 0)
        if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
            raise ValueError(f"Invalid clock time: {when!r}")
        candidate = now_dt.replace(hour=hour, minute=minute, second=second, microsecond=0)
        if candidate <= now_dt:
            candidate += timedelta(days=1)
        return candidate.timestamp()

    iso_candidate = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
    try:
        parsed_dt = datetime.fromisoformat(iso_candidate)
    except ValueError as exc:
        raise ValueError(f"Unable to parse reminder time: {when!r}") from exc

    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=now_dt.tzinfo)
    ts = parsed_dt.timestamp()
    if not math.isfinite(ts) or ts < 0.0:
        raise ValueError(f"Parsed timestamp is invalid: {when!r}")
    return ts


class JarvisScheduler:
    """SQLite WAL-backed timer and reminder scheduler driven by a condition daemon.

    :param db_path: SQLite database file path or ``":memory:"``.
    :type db_path: Path | str
    :param on_trigger: Optional callback invoked with ``(title, message)`` when due.
    :type on_trigger: Callable[[str, str], None] | None

    **Usage example**::

        with JarvisScheduler(":memory:") as sched:
            sched.set_on_trigger(lambda title, msg: print(title, msg))
            sched.start()
            sched.add_timer(5.0, label="break")
    """

    def __init__(
        self,
        db_path: Path | str,
        on_trigger: Callable[[str, str], None] | None = None,
    ) -> None:
        """Initialize SQLite storage and synchronization primitives.

        :param db_path: SQLite database file path or ``":memory:"``.
        :type db_path: Path | str
        :param on_trigger: Optional callback invoked on item trigger.
        :type on_trigger: Callable[[str, str], None] | None
        :return: None.
        :rtype: None

        **Usage example**::

            sched = JarvisScheduler(":memory:")
            sched.close()
        """
        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._conn = _connect_wal(db_path)
        self._on_trigger = on_trigger
        self._running = False
        self._closed = False
        self._thread: threading.Thread | None = None

        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scheduled_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    trigger_at REAL NOT NULL,
                    created_at REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending'
                )
                """
            )
            self._conn.commit()

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> ScheduledItem:
        """Convert a SQLite row into a :class:`ScheduledItem`.

        :param row: SQLite row record.
        :type row: sqlite3.Row
        :return: Hydrated scheduled item.
        :rtype: ScheduledItem

        **Usage example**::

            item = ScheduledItem(1, "reminder", "t", "m", 10.0, 5.0)
            assert item.kind == "reminder"
        """
        return ScheduledItem(
            id=int(row["id"]),
            kind=str(row["kind"]),
            title=str(row["title"]),
            message=str(row["message"]),
            trigger_at=float(row["trigger_at"]),
            created_at=float(row["created_at"]),
            status=str(row["status"]),
        )

    def set_on_trigger(self, callback: Callable[[str, str], None] | None) -> None:
        """Register or clear the trigger callback invoked with ``(title, message)``.

        :param callback: Trigger handler accepting ``(title, message)``, or ``None``.
        :type callback: Callable[[str, str], None] | None
        :return: None.
        :rtype: None

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                sched.set_on_trigger(lambda title, msg: None)
        """
        with self._lock:
            self._on_trigger = callback

    def start(self) -> None:
        """Start the background scheduler daemon thread if not already running.

        :return: None.
        :rtype: None
        :raises RuntimeError: If called after :meth:`close`.

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                sched.start()
        """
        with self._lock:
            if self._closed:
                raise RuntimeError("Cannot start a closed JarvisScheduler")
            if self._running:
                return
            self._running = True
            self._thread = threading.Thread(target=self._run_loop, name="jarvis-scheduler", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background scheduler daemon thread cleanly.

        :param timeout: Maximum seconds to wait for thread shutdown.
        :type timeout: float
        :return: None.
        :rtype: None

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                sched.start()
                sched.stop()
        """
        with self._lock:
            if not self._running:
                return
            self._running = False
            self._cond.notify_all()
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def add_timer(self, duration_seconds: float, label: str = "timer") -> ScheduledItem:
        """Schedule a countdown timer emitting a structured neutral payload.

        :param duration_seconds: Positive finite countdown duration in seconds.
        :type duration_seconds: float
        :param label: Short timer label.
        :type label: str
        :return: Persisted timer item.
        :rtype: ScheduledItem
        :raises ValueError: If ``duration_seconds`` is boolean, non-finite, or ``<= 0``.

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                item = sched.add_timer(30.0, label="tea")
                assert item.title == "tea"
        """
        if isinstance(duration_seconds, bool) or not isinstance(duration_seconds, (int, float)):
            raise ValueError(f"duration_seconds must be a positive number, got {duration_seconds!r}")
        duration = float(duration_seconds)
        if not math.isfinite(duration) or duration <= 0.0:
            raise ValueError(f"duration_seconds must be finite and > 0, got {duration_seconds!r}")

        title = label.strip() or "timer"
        message = f"timer_elapsed label={title} duration_seconds={duration:g}"
        now = time.time()
        return self._insert_item("timer", title, message, now + duration, now)

    def add_reminder(
        self,
        message: str,
        when: str | int | float | datetime,
        title: str = "reminder",
        now: float | datetime | None = None,
    ) -> ScheduledItem:
        """Schedule a reminder at a parsed future or target timestamp.

        :param message: Neutral reminder content payload.
        :type message: str
        :param when: Target time accepted by :func:`parse_reminder_time`.
        :type when: str | int | float | datetime
        :param title: Short reminder title.
        :type title: str
        :param now: Optional reference time for deterministic parsing.
        :type now: float | datetime | None
        :return: Persisted reminder item.
        :rtype: ScheduledItem
        :raises ValueError: If ``message`` is empty or ``when`` is invalid.

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                item = sched.add_reminder("Deploy check", "+15m", title="ops")
                assert item.kind == "reminder"
        """
        clean_message = message.strip()
        if not clean_message:
            raise ValueError("Reminder message must be non-empty")
        trigger_at = parse_reminder_time(when, now=now)
        clean_title = title.strip() or "reminder"
        return self._insert_item("reminder", clean_title, clean_message, trigger_at, time.time())

    def _insert_item(
        self,
        kind: str,
        title: str,
        message: str,
        trigger_at: float,
        created_at: float,
    ) -> ScheduledItem:
        """Insert a scheduled item into SQLite and wake the scheduler loop.

        :param kind: Item kind (``"timer"`` or ``"reminder"``).
        :type kind: str
        :param title: Item title.
        :type title: str
        :param message: Structured item payload.
        :type message: str
        :param trigger_at: Target Unix timestamp.
        :type trigger_at: float
        :param created_at: Creation Unix timestamp.
        :type created_at: float
        :return: Persisted scheduled item.
        :rtype: ScheduledItem

        **Usage example**::

            # Internal helper used by add_timer and add_reminder.
            item = ScheduledItem(1, "timer", "tea", "timer_elapsed", 10.0, 5.0)
        """
        with self._lock:
            cursor = self._conn.execute(
                """
                INSERT INTO scheduled_items (kind, title, message, trigger_at, created_at, status)
                VALUES (?, ?, ?, ?, ?, 'pending')
                """,
                (kind, title, message, trigger_at, created_at),
            )
            self._conn.commit()
            item_id = int(cursor.lastrowid or 0)
            self._cond.notify_all()
        return ScheduledItem(
            id=item_id,
            kind=kind,
            title=title,
            message=message,
            trigger_at=trigger_at,
            created_at=created_at,
            status="pending",
        )

    def list_items(self, include_completed: bool = False) -> list[ScheduledItem]:
        """List scheduled items ordered by trigger timestamp.

        :param include_completed: When ``True``, include triggered and cancelled items.
        :type include_completed: bool
        :return: Ordered list of scheduled items.
        :rtype: list[ScheduledItem]

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                sched.add_timer(10.0, label="check")
                assert len(sched.list_items()) == 1
        """
        with self._lock:
            if include_completed:
                rows = self._conn.execute(
                    "SELECT id, kind, title, message, trigger_at, created_at, status "
                    "FROM scheduled_items ORDER BY trigger_at ASC, id ASC"
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT id, kind, title, message, trigger_at, created_at, status "
                    "FROM scheduled_items WHERE status = 'pending' ORDER BY trigger_at ASC, id ASC"
                ).fetchall()
        return [self._row_to_item(row) for row in rows]

    def cancel(self, item_id: int) -> bool:
        """Cancel a pending scheduled item by its identifier.

        :param item_id: Primary key of the pending item.
        :type item_id: int
        :return: ``True`` if a pending item was cancelled, ``False`` otherwise.
        :rtype: bool

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                item = sched.add_timer(60.0)
                assert sched.cancel(item.id) is True
        """
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE scheduled_items SET status = 'cancelled' WHERE id = ? AND status = 'pending'",
                (item_id,),
            )
            self._conn.commit()
            cancelled = int(cursor.rowcount) > 0
            if cancelled:
                self._cond.notify_all()
        return cancelled

    def _run_loop(self) -> None:
        """Background condition loop dispatching due items until stopped.

        :return: None.
        :rtype: None

        **Usage example**::

            # Executed automatically in a daemon thread by start().
            pass
        """
        while True:
            due_items: list[ScheduledItem] = []
            callback: Callable[[str, str], None] | None = None
            with self._lock:
                if not self._running:
                    return
                now = time.time()
                rows = self._conn.execute(
                    "SELECT id, kind, title, message, trigger_at, created_at, status "
                    "FROM scheduled_items WHERE status = 'pending' AND trigger_at <= ? "
                    "ORDER BY trigger_at ASC, id ASC",
                    (now,),
                ).fetchall()
                if rows:
                    due_items = [self._row_to_item(row) for row in rows]
                    ids = [(item.id,) for item in due_items]
                    self._conn.executemany(
                        "UPDATE scheduled_items SET status = 'triggered' WHERE id = ?",
                        ids,
                    )
                    self._conn.commit()
                    callback = self._on_trigger
                else:
                    next_row = self._conn.execute(
                        "SELECT MIN(trigger_at) AS next_ts FROM scheduled_items WHERE status = 'pending'"
                    ).fetchone()
                    next_ts = next_row["next_ts"] if next_row is not None else None
                    if next_ts is None:
                        self._cond.wait()
                    else:
                        wait_seconds = max(0.0, float(next_ts) - time.time())
                        if wait_seconds > 0.0:
                            self._cond.wait(timeout=wait_seconds)
                    continue

            if callback is not None:
                for item in due_items:
                    try:
                        callback(item.title, item.message)
                    except Exception:
                        LOGGER.exception("Scheduler trigger callback failed for item id=%s", item.id)

    def close(self) -> None:
        """Stop the background thread and close the SQLite connection.

        :return: None.
        :rtype: None

        **Usage example**::

            sched = JarvisScheduler(":memory:")
            sched.close()
        """
        self.stop()
        with self._lock:
            if not self._closed:
                self._conn.close()
                self._closed = True

    def __enter__(self) -> JarvisScheduler:
        """Enter the context manager returning this scheduler.

        :return: Active scheduler instance.
        :rtype: JarvisScheduler

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                assert sched.list_items() == []
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Exit the context manager and release scheduler resources.

        :param exc_type: Exception class if raised.
        :type exc_type: type[BaseException] | None
        :param exc_val: Exception instance if raised.
        :type exc_val: BaseException | None
        :param exc_tb: Traceback if raised.
        :type exc_tb: TracebackType | None
        :return: None.
        :rtype: None

        **Usage example**::

            with JarvisScheduler(":memory:") as sched:
                sched.add_timer(5.0)
        """
        self.close()


@dataclass(frozen=True)
class WatchdogThresholds:
    """Threshold and cooldown configuration for :class:`SystemWatchdog`.

    :param battery_low_percent: Discharging battery threshold percentage.
    :type battery_low_percent: float
    :param ram_high_percent: High RAM usage threshold percentage.
    :type ram_high_percent: float
    :param gpu_temp_high_c: High GPU temperature threshold in Celsius.
    :type gpu_temp_high_c: float
    :param cooldown_seconds: Minimum seconds between repeated alerts of the same kind.
    :type cooldown_seconds: float

    **Usage example**::

        thresholds = WatchdogThresholds(battery_low_percent=15.0, ram_high_percent=90.0)
        assert thresholds.cooldown_seconds == 900.0
    """

    battery_low_percent: float = 20.0
    ram_high_percent: float = 92.0
    gpu_temp_high_c: float = 85.0
    cooldown_seconds: float = 900.0


def _default_battery_reader() -> tuple[float, bool] | None:
    """Read battery percentage and plugged state via ``psutil``.

    :return: Tuple ``(percent, power_plugged)`` or ``None`` if unavailable.
    :rtype: tuple[float, bool] | None

    **Usage example**::

        reading = _default_battery_reader()
    """
    battery = psutil.sensors_battery()
    if battery is None:
        return None
    return float(battery.percent), bool(battery.power_plugged)


def _default_ram_reader() -> float | None:
    """Read system RAM usage percentage via ``psutil``.

    :return: Memory usage percentage.
    :rtype: float | None

    **Usage example**::

        ram_pct = _default_ram_reader()
    """
    return float(psutil.virtual_memory().percent)


def _default_gpu_temp_reader() -> float | None:
    """Read highest GPU temperature in Celsius from ``nvidia-smi`` or ``psutil`` sensors.

    :return: Maximum GPU sensor temperature in Celsius, or ``None`` if absent.
    :rtype: float | None

    **Usage example**::

        gpu_c = _default_gpu_temp_reader()
    """
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            proc = subprocess.run(
                [nvidia_smi, "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                nvidia_temps = [
                    float(line.strip())
                    for line in proc.stdout.splitlines()
                    if line.strip()
                ]
                if nvidia_temps:
                    return max(nvidia_temps)
        except (OSError, ValueError, subprocess.SubprocessError):
            LOGGER.debug("Unable to read NVIDIA GPU temperature via nvidia-smi", exc_info=True)

    if not hasattr(psutil, "sensors_temperatures"):
        return None
    try:
        sensors = psutil.sensors_temperatures() or {}
    except (OSError, RuntimeError):
        LOGGER.debug("Unable to read hardware temperature sensors", exc_info=True)
        return None

    temps: list[float] = []
    for chip_name, entries in sensors.items():
        lowered = chip_name.lower()
        if any(token in lowered for token in ("gpu", "amdgpu", "nvidia", "nouveau", "radeon")):
            for entry in entries:
                if entry.current is not None and math.isfinite(entry.current):
                    temps.append(float(entry.current))
    return max(temps) if temps else None


class SystemWatchdog:
    """Low-overhead proactive hardware monitor with per-alert cooldown suppression.

    Emits structured neutral tuples such as ``("battery_low", "battery=14% discharging")``,
    ``("ram_high", "ram=95%")``, and ``("gpu_hot", "gpu_temp=90C")``.

    :param thresholds: Optional hardware alert thresholds.
    :type thresholds: WatchdogThresholds | None
    :param on_alert: Optional callback invoked with ``(alert_key, payload)``.
    :type on_alert: Callable[[str, str], None] | None
    :param poll_interval: Seconds between background checks.
    :type poll_interval: float
    :param enabled: Initial enabled state.
    :type enabled: bool
    :param battery_reader: Optional injectable battery reader for testing.
    :type battery_reader: Callable[[], tuple[float, bool] | None] | None
    :param ram_reader: Optional injectable RAM usage reader for testing.
    :type ram_reader: Callable[[], float | None] | None
    :param gpu_temp_reader: Optional injectable GPU temperature reader for testing.
    :type gpu_temp_reader: Callable[[], float | None] | None

    **Usage example**::

        wd = SystemWatchdog(ram_reader=lambda: 95.0)
        assert ("ram_high", "ram=95%") in wd.check_once(now=1000.0)
    """

    def __init__(
        self,
        thresholds: WatchdogThresholds | None = None,
        on_alert: Callable[[str, str], None] | None = None,
        poll_interval: float = 30.0,
        enabled: bool = True,
        battery_reader: Callable[[], tuple[float, bool] | None] | None = None,
        ram_reader: Callable[[], float | None] | None = None,
        gpu_temp_reader: Callable[[], float | None] | None = None,
    ) -> None:
        """Initialize watchdog thresholds, readers, and synchronization state.

        :param thresholds: Optional hardware alert thresholds.
        :type thresholds: WatchdogThresholds | None
        :param on_alert: Optional callback invoked with ``(alert_key, payload)``.
        :type on_alert: Callable[[str, str], None] | None
        :param poll_interval: Seconds between background checks.
        :type poll_interval: float
        :param enabled: Initial enabled state.
        :type enabled: bool
        :param battery_reader: Optional injectable battery reader.
        :type battery_reader: Callable[[], tuple[float, bool] | None] | None
        :param ram_reader: Optional injectable RAM reader.
        :type ram_reader: Callable[[], float | None] | None
        :param gpu_temp_reader: Optional injectable GPU temperature reader.
        :type gpu_temp_reader: Callable[[], float | None] | None
        :return: None.
        :rtype: None
        :raises ValueError: If ``poll_interval`` is not positive and finite.

        **Usage example**::

            wd = SystemWatchdog(poll_interval=15.0)
            assert wd.enabled is True
        """
        if isinstance(poll_interval, bool) or not math.isfinite(poll_interval) or poll_interval <= 0.0:
            raise ValueError(f"poll_interval must be positive and finite, got {poll_interval!r}")
        self._thresholds = thresholds or WatchdogThresholds()
        self._on_alert = on_alert
        self._poll_interval = float(poll_interval)
        self._enabled = bool(enabled)
        self._battery_reader = battery_reader or _default_battery_reader
        self._ram_reader = ram_reader or _default_ram_reader
        self._gpu_temp_reader = gpu_temp_reader or _default_gpu_temp_reader
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_alerts: dict[str, float] = {}

    @property
    def enabled(self) -> bool:
        """Return whether proactive hardware monitoring is enabled.

        :return: ``True`` when monitoring is active.
        :rtype: bool

        **Usage example**::

            wd = SystemWatchdog(enabled=False)
            assert wd.enabled is False
        """
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        """Enable or disable hardware alert evaluation.

        :param enabled: New enabled state.
        :type enabled: bool
        :return: None.
        :rtype: None

        **Usage example**::

            wd = SystemWatchdog()
            wd.set_enabled(False)
        """
        with self._lock:
            self._enabled = bool(enabled)

    def set_on_alert(self, callback: Callable[[str, str], None] | None) -> None:
        """Register or clear the alert callback invoked with ``(key, payload)``.

        :param callback: Alert handler accepting ``(alert_key, payload)``, or ``None``.
        :type callback: Callable[[str, str], None] | None
        :return: None.
        :rtype: None

        **Usage example**::

            wd = SystemWatchdog()
            wd.set_on_alert(lambda key, payload: print(key, payload))
        """
        with self._lock:
            self._on_alert = callback

    def check_once(self, now: float | None = None) -> list[tuple[str, str]]:
        """Evaluate all hardware metrics once and emit non-cooled-down alerts.

        :param now: Optional timestamp in seconds for deterministic cooldown checks.
        :type now: float | None
        :return: List of emitted ``(alert_key, payload)`` tuples.
        :rtype: list[tuple[str, str]]

        **Usage example**::

            wd = SystemWatchdog(gpu_temp_reader=lambda: 90.0)
            assert ("gpu_hot", "gpu_temp=90C") in wd.check_once(now=100.0)
        """
        with self._lock:
            if not self._enabled:
                return []
            thresholds = self._thresholds
            callback = self._on_alert

        now_ts = time.time() if now is None else float(now)
        candidates: list[tuple[str, str]] = []

        battery = self._battery_reader()
        if battery is not None:
            percent, plugged = battery
            if not plugged and percent <= thresholds.battery_low_percent:
                candidates.append(("battery_low", f"battery={round(percent)}% discharging"))

        ram_pct = self._ram_reader()
        if ram_pct is not None and ram_pct >= thresholds.ram_high_percent:
            candidates.append(("ram_high", f"ram={round(ram_pct)}%"))

        gpu_c = self._gpu_temp_reader()
        if gpu_c is not None and gpu_c >= thresholds.gpu_temp_high_c:
            candidates.append(("gpu_hot", f"gpu_temp={round(gpu_c)}C"))

        emitted: list[tuple[str, str]] = []
        with self._lock:
            for key, payload in candidates:
                last_ts = self._last_alerts.get(key)
                if last_ts is None or (now_ts - last_ts) >= thresholds.cooldown_seconds:
                    self._last_alerts[key] = now_ts
                    emitted.append((key, payload))

        if callback is not None:
            for key, payload in emitted:
                try:
                    callback(key, payload)
                except Exception:
                    LOGGER.exception("Watchdog alert callback failed for key=%s", key)
        return emitted

    def _run_loop(self) -> None:
        """Background daemon polling loop running until stopped.

        :return: None.
        :rtype: None

        **Usage example**::

            # Executed automatically in a daemon thread by start().
            pass
        """
        while not self._stop_event.is_set():
            try:
                self.check_once()
            except Exception:
                LOGGER.exception("SystemWatchdog check_once raised an unexpected error")
            self._stop_event.wait(timeout=self._poll_interval)

    def start(self) -> None:
        """Start the background hardware monitoring daemon thread.

        :return: None.
        :rtype: None

        **Usage example**::

            wd = SystemWatchdog(poll_interval=60.0)
            wd.start()
            wd.stop()
        """
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._run_loop, name="jarvis-watchdog", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Stop the background hardware monitoring daemon thread cleanly.

        :param timeout: Maximum seconds to wait for thread shutdown.
        :type timeout: float
        :return: None.
        :rtype: None

        **Usage example**::

            wd = SystemWatchdog()
            wd.start()
            wd.stop()
        """
        self._stop_event.set()
        with self._lock:
            thread = self._thread
            self._thread = None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
