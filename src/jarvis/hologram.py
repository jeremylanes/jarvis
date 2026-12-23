"""
Marvel J.A.R.V.I.S. Holographic AI Core Renderer and Controller.

This module provides a cinematic, movie-grade PySide6 recreation of the iconic
golden-amber J.A.R.V.I.S. hologram from *Avengers: Age of Ultron*. It uses true
optical additive light blending (``QPainter.CompositionMode_Plus``), pre-rendered
soft radial glow sprites, spherical Fresnel volumetric lighting, 3D tilted
concentric holographic orbital bands, graceful sweeping energy ribbons,
audio-reactive liquid-light acoustic corona halos, and an incandescent
multi-pass plasma nucleus.

Supported hologram states (with smooth exponential cross-fading):

- ``"idle"`` -- Serene warm amber-gold core with gentle 3D orbital drift.
- ``"listening"`` -- Attentive glow with delicate cyan-gold outer focus arcs.
- ``"thinking"`` -- Accelerated counter-rotating shells and racing data streaks.
- ``"speaking"`` -- Voice-driven solar expansion and silky harmonic corona waves.

Public API:

- :data:`HOLOGRAM_STATES` -- Tuple of valid hologram state names.
- :data:`STATE_TO_CODE` -- Mapping from state name to shared-memory integer code.
- :data:`CODE_TO_STATE` -- Mapping from shared-memory integer code to state name.
- :class:`JarvisWidget` -- Frameless translucent PySide6 holographic widget.
- :class:`JarvisHologram` -- Multiprocessing controller for process-isolated UI.
- :func:`attach_to_tts` -- Connects a controller to a TTS pipeline instance.
- :func:`render_state_preview` -- Renders any state offscreen to a PNG file.

**Usage example**::

    import time
    from jarvis.hologram import JarvisHologram

    hologram = JarvisHologram()
    hologram.start()
    hologram.set_state("listening")
    time.sleep(1.5)
    hologram.set_state("speaking")
    hologram.push_amplitude(0.75)
    time.sleep(2.0)
    hologram.stop()
"""

import math
import multiprocessing as mp
import os
import random
import signal
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from PySide6.QtCore import QObject, QRectF, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QBrush, QColor, QImage, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient, QScreen
from PySide6.QtWidgets import QApplication, QMenu, QWidget

# Canvas geometry and 3D projection constants
W = H = 460
FPS = 45
CORE_RADIUS = 114.0
FOCAL_DIST = 540.0
CAMERA_Z = 490.0

# Canonical state identifiers and shared-memory integer codes
HOLOGRAM_STATES: tuple[str, ...] = ("idle", "listening", "thinking", "speaking")
STATE_TO_CODE: dict[str, int] = {state: idx for idx, state in enumerate(HOLOGRAM_STATES)}
CODE_TO_STATE: dict[int, str] = {idx: state for idx, state in enumerate(HOLOGRAM_STATES)}


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """
    Clamp a numeric value inclusively between ``low`` and ``high``.

    :param value: Input numeric value.
    :type value: float
    :param low: Lower bound.
    :type low: float
    :param high: Upper bound.
    :type high: float
    :return: Clamped float value.
    :rtype: float

    **Usage example**::

        bounded = clamp(1.4, 0.0, 1.0)
    """
    return max(low, min(high, float(value)))


def lerp(a: float, b: float, t: float) -> float:
    """
    Linearly interpolate between two float values.

    :param a: Start value.
    :type a: float
    :param b: End value.
    :type b: float
    :param t: Interpolation factor clamped to [0.0, 1.0].
    :type t: float
    :return: Interpolated float value.
    :rtype: float

    **Usage example**::

        midpoint = lerp(0.0, 100.0, 0.5)
    """
    factor = clamp(t, 0.0, 1.0)
    return a + (b - a) * factor


def validate_state(state: str) -> str:
    """
    Validate that a hologram state name belongs to :data:`HOLOGRAM_STATES`.

    :param state: Candidate hologram state name.
    :type state: str
    :return: Validated state string.
    :rtype: str
    :raises ValueError: If ``state`` is not one of :data:`HOLOGRAM_STATES`.

    **Usage example**::

        valid = validate_state("thinking")
    """
    if not isinstance(state, str) or state not in STATE_TO_CODE:
        allowed = ", ".join(HOLOGRAM_STATES)
        raise ValueError(f"Invalid hologram state {state!r}. Expected one of: {allowed}")
    return state


def _create_radial_sprite(size: int, stops: list[tuple[float, QColor]]) -> QPixmap:
    """
    Pre-render a soft radial optical glow sprite onto a transparent QPixmap.

    :param size: Width and height of the square sprite in pixels.
    :type size: int
    :param stops: Sequence of ``(position, QColor)`` gradient stops from 0.0 to 1.0.
    :type stops: list[tuple[float, QColor]]
    :return: Pre-rendered transparent QPixmap sprite.
    :rtype: PySide6.QtGui.QPixmap

    **Usage example**::

        sprite = _create_radial_sprite(64, [(0.0, QColor(255, 220, 120, 255)), (1.0, QColor(255, 140, 0, 0))])
    """
    image = QImage(size, size, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.Antialiasing)
    center = size / 2.0
    grad = QRadialGradient(center, center, center)
    for pos, color in stops:
        grad.setColorAt(pos, color)
    painter.setPen(Qt.NoPen)
    painter.setBrush(QBrush(grad))
    painter.drawEllipse(QRectF(0.0, 0.0, float(size), float(size)))
    painter.end()
    return QPixmap.fromImage(image)


def _build_closed_spline_path(points: list[tuple[float, float]]) -> QPainterPath:
    """
    Build a smooth closed Catmull-Rom cubic Bezier path through 2D points.

    :param points: Ordered list of ``(x, y)`` control vertices around a closed loop.
    :type points: list[tuple[float, float]]
    :return: Smooth closed QPainterPath.
    :rtype: PySide6.QtGui.QPainterPath

    **Usage example**::

        path = _build_closed_spline_path([(0.0, 10.0), (10.0, 0.0), (0.0, -10.0), (-10.0, 0.0)])
    """
    path = QPainterPath()
    count = len(points)
    if count < 3:
        return path

    path.moveTo(points[0][0], points[0][1])
    for i in range(count):
        p0 = points[(i - 1) % count]
        p1 = points[i]
        p2 = points[(i + 1) % count]
        p3 = points[(i + 2) % count]

        c1x = p1[0] + (p2[0] - p0[0]) / 6.0
        c1y = p1[1] + (p2[1] - p0[1]) / 6.0
        c2x = p2[0] - (p3[0] - p1[0]) / 6.0
        c2y = p2[1] - (p3[1] - p1[1]) / 6.0
        path.cubicTo(c1x, c1y, c2x, c2y, p2[0], p2[1])
    path.closeSubpath()
    return path


def _build_open_spline_path(points: list[tuple[float, float]]) -> QPainterPath:
    """
    Build a smooth open Catmull-Rom cubic Bezier curve through 2D points.

    :param points: Ordered list of ``(x, y)`` vertices along an open curve.
    :type points: list[tuple[float, float]]
    :return: Smooth open QPainterPath.
    :rtype: PySide6.QtGui.QPainterPath

    **Usage example**::

        path = _build_open_spline_path([(0.0, 0.0), (15.0, 8.0), (30.0, 2.0)])
    """
    path = QPainterPath()
    count = len(points)
    if count < 2:
        return path

    path.moveTo(points[0][0], points[0][1])
    if count == 2:
        path.lineTo(points[1][0], points[1][1])
        return path

    for i in range(count - 1):
        p0 = points[max(0, i - 1)]
        p1 = points[i]
        p2 = points[i + 1]
        p3 = points[min(count - 1, i + 2)]

        c1x = p1[0] + (p2[0] - p0[0]) / 6.0
        c1y = p1[1] + (p2[1] - p0[1]) / 6.0
        c2x = p2[0] - (p3[0] - p1[0]) / 6.0
        c2y = p2[1] - (p3[1] - p1[1]) / 6.0
        path.cubicTo(c1x, c1y, c2x, c2y, p2[0], p2[1])
    return path


class _Bridge(QObject):
    """
    Signal bridge for thread-safe widget shutdown across Qt event loop boundaries.

    :cvar do_close: Signal requesting safe closure of the holographic widget.
    :type do_close: PySide6.QtCore.Signal

    **Usage example**::

        bridge = _Bridge()
        bridge.do_close.emit()
    """

    do_close = Signal()


class JarvisWidget(QWidget):
    """
    Frameless translucent PySide6 widget rendering the J.A.R.V.I.S. holographic core.

    Combines pre-rendered optical glow sprites, spherical Fresnel volumetric light,
    3D tilted concentric orbital bands, graceful sweeping spherical ribbons,
    audio-reactive silky harmonic wave halos, an incandescent multi-pass plasma
    nucleus, and depth-modulated floating golden motes composited with true
    additive light blending.

    :param start_timer: Whether to start the internal animation QTimer on init.
    :type start_timer: bool

    **Usage example**::

        widget = JarvisWidget(start_timer=False)
        widget.set_state("speaking")
        widget.push_amplitude(0.8)
    """

    def __init__(self, start_timer: bool = True) -> None:
        """
        Initialize window attributes, optical glow sprites, and 3D scene geometry.

        :param start_timer: If True, starts the periodic redraw QTimer.
        :type start_timer: bool

        **Usage example**::

            widget = JarvisWidget()
        """
        super().__init__()

        flags = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
        self.setWindowFlags(flags)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.setFocusPolicy(Qt.NoFocus)
        self.resize(W, H)

        self._position_top_right()

        self._t: float = 0.0
        self._amp: float = 0.0
        self._energy: float = 0.0
        self._speaking: bool = False
        self._state: str = "idle"
        self._state_weights: dict[str, float] = {
            "idle": 1.0,
            "listening": 0.0,
            "thinking": 0.0,
            "speaking": 0.0,
        }
        self._pulse_progress: float = 1.0
        self._pulse_strength: float = 0.0
        self._lock = threading.Lock()
        self._drag_pos = None

        self._sprites: dict[str, QPixmap] = {}
        self._shells: list[dict] = []
        self._ribbons: list[dict] = []
        self._cloud_nodes: list[dict] = []
        self._motes: list[dict] = []

        self._build_glow_sprites()
        self._init_shells()
        self._init_ribbons()
        self._init_volumetric_cloud(48)
        self._init_motes(64)

        self._bridge = _Bridge()
        self._bridge.do_close.connect(self._on_close)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        if start_timer:
            self._timer.start(1000 // FPS)

    def _build_glow_sprites(self) -> None:
        """
        Pre-render soft multi-stop radial glow sprites for additive compositing.

        **Usage example**::

            widget._build_glow_sprites()
        """
        self._sprites["amber_glow"] = _create_radial_sprite(
            128,
            [
                (0.00, QColor(255, 205, 95, 195)),
                (0.20, QColor(255, 148, 22, 138)),
                (0.45, QColor(225, 86, 4, 62)),
                (0.72, QColor(140, 38, 0, 18)),
                (1.00, QColor(70, 14, 0, 0)),
            ],
        )
        self._sprites["gold_spark"] = _create_radial_sprite(
            64,
            [
                (0.00, QColor(255, 255, 246, 255)),
                (0.14, QColor(255, 238, 165, 230)),
                (0.32, QColor(255, 174, 42, 118)),
                (0.62, QColor(220, 96, 5, 30)),
                (1.00, QColor(130, 36, 0, 0)),
            ],
        )
        self._sprites["cyan_halo"] = _create_radial_sprite(
            96,
            [
                (0.00, QColor(228, 250, 255, 235)),
                (0.18, QColor(110, 215, 255, 168)),
                (0.45, QColor(56, 189, 248, 70)),
                (0.75, QColor(20, 120, 210, 16)),
                (1.00, QColor(0, 60, 140, 0)),
            ],
        )
        self._sprites["plasma_heart"] = _create_radial_sprite(
            180,
            [
                (0.00, QColor(255, 255, 250, 255)),
                (0.11, QColor(255, 246, 198, 250)),
                (0.24, QColor(255, 206, 78, 208)),
                (0.42, QColor(255, 136, 16, 122)),
                (0.66, QColor(198, 68, 0, 42)),
                (0.86, QColor(108, 24, 0, 10)),
                (1.00, QColor(45, 6, 0, 0)),
            ],
        )

    def _init_shells(self) -> None:
        """
        Configure balanced 3D tilted concentric holographic orbital shells.

        Shells are arranged symmetrically across spherical inclinations with
        distinct visual hierarchy: translucent wide light bands, crisp gyro
        rings, and precision micro-tick telemetry rings.

        **Usage example**::

            widget._init_shells()
        """
        self._shells = [
            # Inner crisp gyro ring
            {
                "radius": 0.44,
                "tilt_x": 0.56,
                "tilt_y": -0.34,
                "tilt_z": 0.16,
                "spin": 0.68,
                "width": 1.25,
                "band_width": 0.0,
                "segments": [(0.0, 2.55), (2.95, 5.75)],
                "ticks": 0,
                "alpha": 0.84,
                "streaks": 1,
            },
            # Mid translucent holographic light band (signature Avengers arc band)
            {
                "radius": 0.62,
                "tilt_x": -0.74,
                "tilt_y": 0.48,
                "tilt_z": -0.22,
                "spin": -0.48,
                "width": 1.15,
                "band_width": 5.5,
                "segments": [(0.15, 1.85), (2.30, 4.15), (4.65, 6.02)],
                "ticks": 28,
                "alpha": 0.80,
                "streaks": 2,
            },
            # Primary equatorial hero telemetry ring
            {
                "radius": 0.78,
                "tilt_x": 1.12,
                "tilt_y": 0.36,
                "tilt_z": 0.24,
                "spin": 0.36,
                "width": 1.35,
                "band_width": 0.0,
                "segments": [(0.0, 2.75), (3.12, 5.90)],
                "ticks": 40,
                "alpha": 0.88,
                "streaks": 2,
            },
            # Orthogonal polar-tilted structural ring
            {
                "radius": 0.88,
                "tilt_x": 0.26,
                "tilt_y": 1.16,
                "tilt_z": -0.30,
                "spin": -0.30,
                "width": 1.10,
                "band_width": 4.2,
                "segments": [(0.25, 1.95), (2.45, 4.35), (4.85, 6.10)],
                "ticks": 0,
                "alpha": 0.76,
                "streaks": 2,
            },
            # Spherical meridian containment ring (full subtle hairline + micro ticks)
            {
                "radius": 0.98,
                "tilt_x": -0.46,
                "tilt_y": -0.68,
                "tilt_z": 0.54,
                "spin": 0.22,
                "width": 1.20,
                "band_width": 0.0,
                "segments": [(0.0, math.tau)],
                "ticks": 56,
                "alpha": 0.72,
                "streaks": 2,
            },
            # Outer delicate segmented telemetry shell
            {
                "radius": 1.09,
                "tilt_x": 0.78,
                "tilt_y": -0.52,
                "tilt_z": -0.38,
                "spin": -0.18,
                "width": 1.05,
                "band_width": 3.4,
                "segments": [(0.10, 1.55), (2.15, 3.70), (4.25, 5.75)],
                "ticks": 32,
                "alpha": 0.64,
                "streaks": 1,
            },
            # Outer gossamer horizon arc
            {
                "radius": 1.18,
                "tilt_x": -0.24,
                "tilt_y": 0.42,
                "tilt_z": 0.62,
                "spin": 0.14,
                "width": 0.85,
                "band_width": 0.0,
                "segments": [(0.35, 2.25), (3.45, 5.40)],
                "ticks": 0,
                "alpha": 0.50,
                "streaks": 1,
            },
        ]

    def _init_ribbons(self) -> None:
        """
        Configure graceful, low-frequency 3D spherical aurora light ribbons.

        Uses smooth wide-sweeping harmonic paths (never jagged or tangled) that
        wrap cleanly around the holographic core and carry luminous energy comets.

        **Usage example**::

            widget._init_ribbons()
        """
        self._ribbons = [
            {
                "radius": 0.58,
                "freq_v": 2.0,
                "lat_amp": 0.24,
                "phase": 0.0,
                "tilt_x": 0.44,
                "tilt_y": 0.26,
                "speed": 0.30,
                "pulse_speed": 0.34,
                "width": 0.90,
            },
            {
                "radius": 0.74,
                "freq_v": 3.0,
                "lat_amp": 0.22,
                "phase": 2.1,
                "tilt_x": -0.76,
                "tilt_y": 0.52,
                "speed": -0.24,
                "pulse_speed": 0.29,
                "width": 0.85,
            },
            {
                "radius": 0.92,
                "freq_v": 2.0,
                "lat_amp": 0.26,
                "phase": 4.2,
                "tilt_x": 0.88,
                "tilt_y": -0.58,
                "speed": 0.20,
                "pulse_speed": 0.32,
                "width": 0.82,
            },
        ]

    def _init_volumetric_cloud(self, count: int = 48) -> None:
        """
        Generate 3D volumetric golden plasma nodes suspended inside the sphere.

        Creates the iconic luminous golden depth cloud inside the Age of Ultron
        J.A.R.V.I.S. core using soft optical bokeh sprites rather than wireframes.

        :param count: Number of suspended volumetric plasma nodes.
        :type count: int

        **Usage example**::

            widget._init_volumetric_cloud(48)
        """
        rng = random.Random(201505)
        self._cloud_nodes.clear()
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        for idx in range(count):
            y_norm = 1.0 - (idx / max(1, count - 1)) * 2.0
            r_xy = math.sqrt(max(0.0, 1.0 - y_norm * y_norm))
            theta = golden_angle * idx
            shell_r = CORE_RADIUS * rng.uniform(0.30, 0.88)
            self._cloud_nodes.append(
                {
                    "x": math.cos(theta) * r_xy * shell_r,
                    "y": y_norm * shell_r,
                    "z": math.sin(theta) * r_xy * shell_r,
                    "size": rng.uniform(9.0, 22.0),
                    "spark_size": rng.uniform(3.0, 6.2),
                    "phase": rng.uniform(0.0, math.tau),
                    "freq": rng.uniform(1.4, 3.6),
                }
            )

    def _init_motes(self, count: int = 64) -> None:
        """
        Generate deterministic 3D orbiting luminous data motes around the orb.

        :param count: Number of floating light motes to create.
        :type count: int

        **Usage example**::

            widget._init_motes(64)
        """
        rng = random.Random(2015)
        self._motes.clear()
        for idx in range(count):
            u = rng.uniform(-1.0, 1.0)
            theta = rng.uniform(0.0, math.tau)
            phi = math.acos(u)
            radius = CORE_RADIUS * rng.uniform(0.50, 1.40)
            self._motes.append(
                {
                    "radius": radius,
                    "theta": theta,
                    "phi": phi,
                    "omega": rng.uniform(0.09, 0.34) * (1.0 if idx % 2 == 0 else -1.0),
                    "bob_freq": rng.uniform(0.45, 1.4),
                    "twinkle_freq": rng.uniform(1.6, 4.0),
                    "phase": rng.uniform(0.0, math.tau),
                    "size": rng.uniform(4.2, 10.5),
                    "cyan_eligible": idx % 3 == 0,
                }
            )

    def _position_top_right(self) -> None:
        """
        Position the floating hologram cleanly near the top-right corner of the screen.

        **Usage example**::

            widget._position_top_right()
        """
        screen: QScreen | None = QApplication.primaryScreen()
        if not screen:
            return
        geom = screen.availableGeometry()
        margin = 20
        tx = geom.right() - W - margin
        ty = geom.top() + margin
        if self.x() != tx or self.y() != ty:
            self.move(tx, ty)

    def set_state(self, state: str) -> None:
        """
        Set the target visual state of the hologram in a thread-safe manner.

        :param state: Target state from :data:`HOLOGRAM_STATES`.
        :type state: str
        :raises ValueError: If ``state`` is not a recognized state name.

        **Usage example**::

            widget.set_state("thinking")
        """
        validated = validate_state(state)
        with self._lock:
            self._state = validated
            self._speaking = validated == "speaking"

    def get_state(self) -> str:
        """
        Return the current target visual state of the hologram.

        :return: Active state name.
        :rtype: str

        **Usage example**::

            current = widget.get_state()
        """
        with self._lock:
            return self._state

    def push_amplitude(self, rms: float) -> None:
        """
        Update the incoming voice RMS amplitude in a thread-safe manner.

        :param rms: Audio RMS amplitude clamped to [0.0, 1.0].
        :type rms: float

        **Usage example**::

            widget.push_amplitude(0.65)
        """
        clamped = clamp(rms, 0.0, 1.0)
        with self._lock:
            self._amp = clamped

    def set_speaking(self, speaking: bool) -> None:
        """
        Toggle speaking state for backward compatibility with existing callers.

        :param speaking: True to enter ``"speaking"``, False to return to ``"idle"``.
        :type speaking: bool

        **Usage example**::

            widget.set_speaking(True)
        """
        with self._lock:
            flag = bool(speaking)
            self._speaking = flag
            if flag:
                self._state = "speaking"
            elif self._state == "speaking":
                self._state = "idle"

    def pulse(self, intensity: float = 0.8) -> None:
        """
        Trigger a smooth radial golden energy ripple across the hologram.

        :param intensity: Pulse intensity clamped to [0.0, 1.0].
        :type intensity: float

        **Usage example**::

            widget.pulse(0.85)
        """
        clamped = clamp(intensity, 0.0, 1.0)
        with self._lock:
            self._pulse_progress = 0.0
            self._pulse_strength = clamped

    def set_preview_snapshot(
        self,
        state: str,
        amplitude: float = 0.0,
        time_offset: float = 1.75,
        pulse_progress: float = 1.0,
        pulse_strength: float = 0.0,
    ) -> None:
        """
        Configure deterministic visual state for headless offscreen snapshot rendering.

        :param state: Target hologram state to display at full weight.
        :type state: str
        :param amplitude: Normalized audio RMS amplitude in [0.0, 1.0].
        :type amplitude: float
        :param time_offset: Animation timestamp in seconds.
        :type time_offset: float
        :param pulse_progress: Radial pulse progression in [0.0, 1.0].
        :type pulse_progress: float
        :param pulse_strength: Radial pulse intensity in [0.0, 1.0].
        :type pulse_strength: float
        :raises ValueError: If ``state`` is invalid.

        **Usage example**::

            widget.set_preview_snapshot("speaking", amplitude=0.85, time_offset=2.0)
        """
        validated = validate_state(state)
        amp = clamp(amplitude, 0.0, 1.0)
        with self._lock:
            self._state = validated
            self._speaking = validated == "speaking"
            self._amp = amp
            self._t = float(time_offset)
            for name in HOLOGRAM_STATES:
                self._state_weights[name] = 1.0 if name == validated else 0.0
            base_energy = {
                "idle": 0.04,
                "listening": 0.16,
                "thinking": 0.34,
                "speaking": 0.24,
            }[validated]
            self._energy = max(base_energy, amp)
            self._pulse_progress = clamp(pulse_progress, 0.0, 1.0)
            self._pulse_strength = clamp(pulse_strength, 0.0, 1.0)

    def request_close(self) -> None:
        """
        Emit a thread-safe request to close the widget and exit the Qt loop.

        **Usage example**::

            widget.request_close()
        """
        self._bridge.do_close.emit()

    @Slot()
    def _on_close(self) -> None:
        """
        Stop the animation timer and close the widget on the Qt main thread.

        **Usage example**::

            widget._on_close()
        """
        if hasattr(self, "_timer") and self._timer.isActive():
            self._timer.stop()
        self.close()
        app = QApplication.instance()
        if app:
            app.quit()

    def mousePressEvent(self, event) -> None:
        """
        Capture initial cursor offset for left-button dragging of the hologram.

        :param event: Qt mouse press event.
        :type event: PySide6.QtGui.QMouseEvent

        **Usage example**::

            # Handled automatically by Qt when dragging the floating hologram
        """
        if event.button() == Qt.LeftButton:
            self._drag_pos = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            event.accept()

    def contextMenuEvent(self, event) -> None:
        """
        Display a sleek Stark-styled right-click menu on the floating hologram orb.

        Allows snapping the hologram back to the top-right corner, toggling
        reduced opacity, or closing the HUD overlay cleanly.

        :param event: Qt context menu event.
        :type event: PySide6.QtGui.QContextMenuEvent

        **Usage example**::

            # Triggered automatically by Qt on right-click
        """
        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background-color: #12151C; color: #FDE68A; border: 1px solid #D97706; padding: 4px; }"
            "QMenu::item:selected { background-color: #B45309; color: #FFFFFF; }"
        )
        with self._lock:
            state_label = self._state.upper()
        header = menu.addAction(f"J.A.R.V.I.S. // {state_label}")
        header.setEnabled(False)
        menu.addSeparator()
        snap_action = menu.addAction("Reset to Top-Right")
        dim_action = menu.addAction("Toggle Opacity")
        close_action = menu.addAction("Hide Hologram")
        chosen = menu.exec(event.globalPos())
        if chosen == snap_action:
            self._position_top_right()
        elif chosen == dim_action:
            self.setWindowOpacity(0.55 if self.windowOpacity() > 0.75 else 1.0)
        elif chosen == close_action:
            self.request_close()

    def mouseMoveEvent(self, event) -> None:
        """
        Reposition the floating hologram window while dragging with the mouse.

        :param event: Qt mouse move event.
        :type event: PySide6.QtGui.QMouseEvent

        **Usage example**::

            # Handled automatically by Qt during drag movement
        """
        if event.buttons() == Qt.LeftButton and self._drag_pos is not None:
            self.move(event.globalPosition().toPoint() - self._drag_pos)
            event.accept()

    def _tick(self) -> None:
        """
        Advance animation clock, smooth state cross-fades, audio envelope, and pulse.

        **Usage example**::

            widget._tick()
        """
        dt = 1.0 / FPS
        self._t += dt

        with self._lock:
            raw_amp = self._amp
            self._amp *= 0.80
            active_state = self._state
            if self._pulse_progress < 1.0:
                self._pulse_progress = min(1.0, self._pulse_progress + dt * 1.15)
                if self._pulse_progress >= 1.0:
                    self._pulse_strength = 0.0

        # Smooth exponential cross-fade across all 4 states
        blend = 1.0 - math.exp(-dt * 6.5)
        for name in HOLOGRAM_STATES:
            target = 1.0 if name == active_state else 0.0
            self._state_weights[name] += (target - self._state_weights[name]) * blend

        w_idle = self._state_weights["idle"]
        w_listen = self._state_weights["listening"]
        w_think = self._state_weights["thinking"]
        w_speak = self._state_weights["speaking"]

        base_energy = w_idle * 0.04 + w_listen * 0.16 + w_think * 0.34 + w_speak * 0.22
        target_energy = max(base_energy, raw_amp)
        attack_release = 0.34 if target_energy > self._energy else 0.09
        self._energy += (target_energy - self._energy) * attack_release

        self.update()

    def _rotate_3d(
        self,
        x: float,
        y: float,
        z: float,
        rx: float,
        ry: float,
        rz: float,
    ) -> tuple[float, float, float]:
        """
        Rotate a 3D point by Euler angles around X, Y, and Z axes.

        :param x: Input X coordinate.
        :type x: float
        :param y: Input Y coordinate.
        :type y: float
        :param z: Input Z coordinate.
        :type z: float
        :param rx: Pitch angle in radians.
        :type rx: float
        :param ry: Yaw angle in radians.
        :type ry: float
        :param rz: Roll angle in radians.
        :type rz: float
        :return: Rotated ``(x, y, z)`` coordinates.
        :rtype: tuple[float, float, float]

        **Usage example**::

            x1, y1, z1 = widget._rotate_3d(10.0, 0.0, 0.0, 0.2, 0.4, 0.1)
        """
        cx_a, sx_a = math.cos(rx), math.sin(rx)
        y1 = y * cx_a - z * sx_a
        z1 = y * sx_a + z * cx_a
        x1 = x

        cy_a, sy_a = math.cos(ry), math.sin(ry)
        x2 = x1 * cy_a + z1 * sy_a
        z2 = -x1 * sy_a + z1 * cy_a
        y2 = y1

        cz_a, sz_a = math.cos(rz), math.sin(rz)
        x3 = x2 * cz_a - y2 * sz_a
        y3 = x2 * sz_a + y2 * cz_a
        return x3, y3, z2

    def _project_3d(self, x: float, y: float, z: float) -> tuple[float, float, float, float]:
        """
        Project a 3D world-space coordinate onto the 2D hologram canvas.

        :param x: World-space X coordinate.
        :type x: float
        :param y: World-space Y coordinate.
        :type y: float
        :param z: World-space Z coordinate.
        :type z: float
        :return: ``(screen_x, screen_y, z_depth, perspective_scale)``.
        :rtype: tuple[float, float, float, float]

        **Usage example**::

            sx, sy, z, scale = widget._project_3d(0.0, 50.0, 20.0)
        """
        z_proj = max(40.0, z + CAMERA_Z)
        scale = FOCAL_DIST / z_proj
        sx = (W * 0.5) + x * scale
        sy = (H * 0.5) + y * scale
        return sx, sy, z, scale

    def _draw_sprite(
        self,
        painter: QPainter,
        sprite_key: str,
        x: float,
        y: float,
        radius: float,
        opacity: float,
    ) -> None:
        """
        Draw a pre-rendered optical glow sprite centered at ``(x, y)``.

        :param painter: Active QPainter instance.
        :type painter: PySide6.QtGui.QPainter
        :param sprite_key: Key in ``self._sprites``.
        :type sprite_key: str
        :param x: Horizontal center coordinate in pixels.
        :type x: float
        :param y: Vertical center coordinate in pixels.
        :type y: float
        :param radius: Half-size of the rendered sprite in pixels.
        :type radius: float
        :param opacity: Opacity multiplier clamped to [0.0, 1.0].
        :type opacity: float

        **Usage example**::

            # Called internally during render_frame
            pass
        """
        if opacity <= 0.005 or radius <= 0.5:
            return
        sprite = self._sprites[sprite_key]
        prev_opacity = painter.opacity()
        painter.setOpacity(prev_opacity * clamp(opacity, 0.0, 1.0))
        target = QRectF(x - radius, y - radius, radius * 2.0, radius * 2.0)
        painter.drawPixmap(target, sprite, QRectF(sprite.rect()))
        painter.setOpacity(prev_opacity)

    def _draw_glow_path(
        self,
        painter: QPainter,
        path: QPainterPath,
        glow_color: QColor,
        core_color: QColor,
        core_width: float,
        glow_mult: float = 3.4,
    ) -> None:
        """
        Stroke a QPainterPath with a soft outer optical bloom and crisp inner core.

        :param painter: Active QPainter configured for additive blending.
        :type painter: PySide6.QtGui.QPainter
        :param path: Smooth geometry path to stroke.
        :type path: PySide6.QtGui.QPainterPath
        :param glow_color: Translucent outer bloom color.
        :type glow_color: PySide6.QtGui.QColor
        :param core_color: Bright core filament color.
        :type core_color: PySide6.QtGui.QColor
        :param core_width: Stroke width of the crisp core filament.
        :type core_width: float
        :param glow_mult: Width multiplier for the soft outer bloom stroke.
        :type glow_mult: float

        **Usage example**::

            # Called internally during render_frame
            pass
        """
        if path.isEmpty():
            return
        painter.setBrush(Qt.NoBrush)

        glow_pen = QPen(glow_color, core_width * glow_mult, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(glow_pen)
        painter.drawPath(path)

        core_pen = QPen(core_color, core_width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        painter.setPen(core_pen)
        painter.drawPath(path)

    def _render_volumetric_aura(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        t: float,
        e: float,
        weights: dict[str, float],
        pulse_prog: float,
        pulse_str: float,
    ) -> None:
        """
        Render Layer 1: deep volumetric solar aura, Fresnel orb rim, and pulse wave.

        :param painter: Active QPainter instance.
        :type painter: PySide6.QtGui.QPainter
        :param cx: Canvas center X.
        :type cx: float
        :param cy: Canvas center Y.
        :type cy: float
        :param t: Animation time in seconds.
        :type t: float
        :param e: Smoothed energy level in [0.0, 1.0].
        :type e: float
        :param weights: Smoothly blended state weights.
        :type weights: dict[str, float]
        :param pulse_prog: Radial pulse progression in [0.0, 1.0].
        :type pulse_prog: float
        :param pulse_str: Radial pulse strength in [0.0, 1.0].
        :type pulse_str: float

        **Usage example**::

            # Called internally by render_frame
            pass
        """
        w_listen = weights["listening"]
        w_think = weights["thinking"]
        w_speak = weights["speaking"]
        breathe = 0.5 + 0.5 * math.sin(t * 1.9)

        # Soft dark-amber volumetric backing for optical contrast on any desktop
        painter.setCompositionMode(QPainter.CompositionMode_SourceOver)
        painter.setPen(Qt.NoPen)
        base_r = min(206.0, 174.0 + e * 22.0 + breathe * 5.0)
        base_grad = QRadialGradient(cx, cy, base_r)
        base_grad.setColorAt(0.00, QColor(126, 40, 0, int(96 + e * 54)))
        base_grad.setColorAt(0.32, QColor(90, 26, 0, int(64 + e * 38)))
        base_grad.setColorAt(0.62, QColor(42, 11, 0, int(26 + e * 18)))
        base_grad.setColorAt(0.84, QColor(16, 4, 0, int(8 + e * 6)))
        base_grad.setColorAt(1.00, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(base_grad))
        painter.drawEllipse(QRectF(cx - base_r, cy - base_r, base_r * 2.0, base_r * 2.0))

        # Additive volumetric solar bloom (bounded well inside 230px half-size)
        painter.setCompositionMode(QPainter.CompositionMode_Plus)
        aura_r = min(214.0, 184.0 + e * 20.0 + w_speak * 8.0 + breathe * 4.0)
        aura_grad = QRadialGradient(cx, cy, aura_r)
        boost = 1.0 + e * 0.42 + w_think * 0.22 + w_speak * 0.30
        aura_grad.setColorAt(0.00, QColor(255, 140, 12, min(255, int(78 * boost))))
        aura_grad.setColorAt(0.28, QColor(235, 92, 4, min(255, int(46 * boost))))
        aura_grad.setColorAt(0.56, QColor(165, 48, 0, min(255, int(19 * boost))))
        aura_grad.setColorAt(0.82, QColor(80, 18, 0, min(255, int(6 * boost))))
        aura_grad.setColorAt(1.00, QColor(0, 0, 0, 0))
        painter.setBrush(QBrush(aura_grad))
        painter.drawEllipse(QRectF(cx - aura_r, cy - aura_r, aura_r * 2.0, aura_r * 2.0))

        # Spherical Fresnel optical rim shell (gives unmistakable 3D holographic globe)
        sphere_r = min(176.0, CORE_RADIUS * (1.16 + e * (0.08 + w_speak * 0.14) - w_listen * 0.03))
        fresnel_grad = QRadialGradient(cx, cy, sphere_r)
        f_alpha = min(255, int(36 + e * 38 + w_speak * 26 + w_think * 18))
        fresnel_grad.setColorAt(0.00, QColor(255, 140, 10, 0))
        fresnel_grad.setColorAt(0.62, QColor(255, 130, 10, int(f_alpha * 0.18)))
        fresnel_grad.setColorAt(0.84, QColor(255, 168, 36, f_alpha))
        fresnel_grad.setColorAt(0.92, QColor(255, 198, 72, int(f_alpha * 0.65)))
        fresnel_grad.setColorAt(1.00, QColor(220, 90, 0, 0))
        painter.setBrush(QBrush(fresnel_grad))
        painter.drawEllipse(QRectF(cx - sphere_r, cy - sphere_r, sphere_r * 2.0, sphere_r * 2.0))

        # Subtle luminous cyan-gold outer atmospheric halo in listening mode
        if w_listen > 0.01:
            cyan_r = min(214.0, 188.0 - math.sin(t * 2.6) * 5.0)
            cyan_grad = QRadialGradient(cx, cy, cyan_r)
            c_alpha = w_listen * (0.86 + 0.14 * math.sin(t * 3.1))
            cyan_grad.setColorAt(0.00, QColor(56, 189, 248, 0))
            cyan_grad.setColorAt(0.50, QColor(56, 189, 248, int(10 * c_alpha)))
            cyan_grad.setColorAt(0.70, QColor(56, 189, 248, int(48 * c_alpha)))
            cyan_grad.setColorAt(0.82, QColor(125, 211, 252, int(24 * c_alpha)))
            cyan_grad.setColorAt(0.93, QColor(30, 130, 210, int(6 * c_alpha)))
            cyan_grad.setColorAt(1.00, QColor(0, 0, 0, 0))
            painter.setBrush(QBrush(cyan_grad))
            painter.drawEllipse(QRectF(cx - cyan_r, cy - cyan_r, cyan_r * 2.0, cyan_r * 2.0))

        # Optional transient radial shockwave pulse
        if pulse_str > 0.01 and pulse_prog < 1.0:
            ease = 1.0 - (1.0 - pulse_prog) ** 2
            fade = (1.0 - pulse_prog) ** 1.6 * pulse_str
            pr = lerp(36.0, 198.0, ease)
            band_w = 24.0
            outer = pr + band_w
            p_grad = QRadialGradient(cx, cy, outer)
            inner_stop = clamp((pr - band_w) / outer, 0.0, 0.90)
            peak_stop = clamp(pr / outer, inner_stop + 0.02, 0.96)
            p_grad.setColorAt(0.0, QColor(255, 190, 60, 0))
            p_grad.setColorAt(inner_stop, QColor(255, 180, 40, 0))
            p_grad.setColorAt(peak_stop, QColor(255, 224, 128, int(115 * fade)))
            p_grad.setColorAt(1.0, QColor(255, 140, 10, 0))
            painter.setBrush(QBrush(p_grad))
            painter.drawEllipse(QRectF(cx - outer, cy - outer, outer * 2.0, outer * 2.0))

    def _render_volumetric_cloud(
        self,
        painter: QPainter,
        t: float,
        e: float,
        weights: dict[str, float],
        global_rx: float,
        global_ry: float,
        global_rz: float,
    ) -> None:
        """
        Render suspended 3D golden plasma cloud nodes for rich internal volume.

        :param painter: Active QPainter in additive mode.
        :type painter: PySide6.QtGui.QPainter
        :param t: Animation time in seconds.
        :type t: float
        :param e: Smoothed audio energy in [0.0, 1.0].
        :type e: float
        :param weights: Smoothly blended state weights.
        :type weights: dict[str, float]
        :param global_rx: Global scene pitch angle in radians.
        :type global_rx: float
        :param global_ry: Global scene yaw angle in radians.
        :type global_ry: float
        :param global_rz: Global scene roll angle in radians.
        :type global_rz: float

        **Usage example**::

            # Called internally by render_frame
            pass
        """
        w_think = weights["thinking"]
        w_speak = weights["speaking"]
        expand = 1.0 + e * (0.10 + w_speak * 0.16)
        cloud_ry = global_ry * 0.85 + t * (0.14 + w_think * 0.36)

        for node in self._cloud_nodes:
            breathe = 1.0 + 0.06 * math.sin(t * node["freq"] + node["phase"]) * (1.0 + e * 1.4)
            x3, y3, z3 = self._rotate_3d(
                node["x"] * expand * breathe,
                node["y"] * expand * breathe,
                node["z"] * expand * breathe,
                global_rx * 0.65,
                cloud_ry,
                global_rz * 0.55,
            )
            sx, sy, zd, scale = self._project_3d(x3, y3, z3)
            depth = clamp((zd + CORE_RADIUS) / (2.0 * CORE_RADIUS), 0.20, 1.0)
            shimmer = 0.55 + 0.45 * math.sin(t * node["freq"] * 1.3 + node["phase"])

            # Soft golden plasma cloud lobe
            lobe_op = depth * shimmer * (0.20 + e * 0.14 + w_speak * 0.10 + w_think * 0.10)
            self._draw_sprite(painter, "amber_glow", sx, sy, node["size"] * scale * (1.0 + e * 0.20), lobe_op)

            # Pinpoint synaptic star node (brighter in thinking state)
            spark_op = depth * shimmer * (0.28 + w_think * 0.42 + e * 0.22)
            self._draw_sprite(painter, "gold_spark", sx, sy, node["spark_size"] * scale, spark_op)

    def _render_holographic_shells(
        self,
        painter: QPainter,
        t: float,
        e: float,
        weights: dict[str, float],
        global_rx: float,
        global_ry: float,
        global_rz: float,
    ) -> None:
        """
        Render Layer 2: 3D perspective-projected concentric holographic orbital shells.

        :param painter: Active QPainter in additive mode.
        :type painter: PySide6.QtGui.QPainter
        :param t: Animation time in seconds.
        :type t: float
        :param e: Smoothed energy level in [0.0, 1.0].
        :type e: float
        :param weights: Smoothly blended state weights.
        :type weights: dict[str, float]
        :param global_rx: Global scene pitch angle in radians.
        :type global_rx: float
        :param global_ry: Global scene yaw angle in radians.
        :type global_ry: float
        :param global_rz: Global scene roll angle in radians.
        :type global_rz: float

        **Usage example**::

            # Called internally by render_frame
            pass
        """
        w_listen = weights["listening"]
        w_think = weights["thinking"]
        w_speak = weights["speaking"]

        speed_mult = 1.0 + w_think * 1.75 + w_speak * 0.50 + e * 0.35
        radius_scale = 1.0 + e * (0.07 + w_speak * 0.12) - w_listen * 0.03
        luminance = 1.0 + e * 0.28 + w_think * 0.32 + w_speak * 0.22

        for idx, shell in enumerate(self._shells):
            r = CORE_RADIUS * shell["radius"] * radius_scale
            spin = t * shell["spin"] * speed_mult
            rx = shell["tilt_x"] + global_rx * 0.42 + math.sin(t * 0.24 + idx * 1.1) * 0.09
            ry = shell["tilt_y"] + global_ry * 0.50 + math.cos(t * 0.20 + idx * 0.8) * 0.09
            rz = shell["tilt_z"] + global_rz * 0.35

            base_alpha = shell["alpha"] * min(1.30, luminance)
            width = shell["width"] * (1.0 + e * 0.14)
            band_w = shell["band_width"]

            for seg_start, seg_end in shell["segments"]:
                arc_span = seg_end - seg_start
                steps = max(20, int(arc_span * 18))
                back_pts: list[tuple[float, float]] = []
                front_pts: list[tuple[float, float]] = []

                def _flush_segment(pts: list[tuple[float, float]], is_front: bool) -> None:
                    """
                    Stroke a depth-partitioned orbital arc segment with additive glow.

                    :param pts: Ordered 2D screen points along the arc segment.
                    :type pts: list[tuple[float, float]]
                    :param is_front: True for the front hemisphere, False for the back.
                    :type is_front: bool

                    **Usage example**::

                        # Invoked internally while splitting front and back 3D arcs
                        pass
                    """
                    if len(pts) < 2:
                        return
                    seg_path = _build_open_spline_path(pts)
                    if is_front:
                        # Optional wide translucent projected light band
                        if band_w > 0.0:
                            band_pen = QPen(
                                QColor(255, 152, 20, min(255, int(24 * base_alpha))),
                                band_w,
                                Qt.SolidLine,
                                Qt.FlatCap,
                                Qt.RoundJoin,
                            )
                            painter.setBrush(Qt.NoBrush)
                            painter.setPen(band_pen)
                            painter.drawPath(seg_path)
                        g_col = QColor(255, 146, 16, min(255, int(36 * base_alpha)))
                        c_col = QColor(
                            255,
                            min(255, int(208 + w_think * 32 + e * 22)),
                            min(255, int(74 + w_think * 72 + e * 42)),
                            min(255, int(162 * base_alpha)),
                        )
                        self._draw_glow_path(painter, seg_path, g_col, c_col, width, 3.0)
                    else:
                        g_col = QColor(205, 80, 6, min(255, int(16 * base_alpha)))
                        c_col = QColor(240, 128, 16, min(255, int(60 * base_alpha)))
                        self._draw_glow_path(painter, seg_path, g_col, c_col, width * 0.72, 2.5)

                for s_i in range(steps + 1):
                    ang = seg_start + (arc_span * s_i / steps) + spin
                    x3, y3, z3 = self._rotate_3d(r * math.cos(ang), r * math.sin(ang), 0.0, rx, ry, rz)
                    sx, sy, z_d, _ = self._project_3d(x3, y3, z3)
                    if z_d >= 0.0:
                        if back_pts:
                            back_pts.append((sx, sy))
                            _flush_segment(back_pts, False)
                            back_pts = []
                        front_pts.append((sx, sy))
                    else:
                        if front_pts:
                            front_pts.append((sx, sy))
                            _flush_segment(front_pts, True)
                            front_pts = []
                        back_pts.append((sx, sy))

                _flush_segment(back_pts, False)
                _flush_segment(front_pts, True)

            # Precision radial data micro-ticks along telemetry shells
            tick_count = shell["ticks"]
            if tick_count > 0:
                tick_front = QPainterPath()
                tick_back = QPainterPath()
                tick_len = 3.0 + (1.0 if idx % 2 == 0 else 0.0)
                for ti in range(tick_count):
                    ang = (math.tau * ti / tick_count) + spin * 1.1
                    cur_len = tick_len * (1.55 if ti % 4 == 0 else 0.75)
                    ca, sa = math.cos(ang), math.sin(ang)
                    x_a, y_a, z_a = self._rotate_3d((r - cur_len) * ca, (r - cur_len) * sa, 0.0, rx, ry, rz)
                    x_b, y_b, z_b = self._rotate_3d((r + cur_len) * ca, (r + cur_len) * sa, 0.0, rx, ry, rz)
                    sxa, sya, za, _ = self._project_3d(x_a, y_a, z_a)
                    sxb, syb, zb, _ = self._project_3d(x_b, y_b, z_b)
                    if (za + zb) * 0.5 >= 0.0:
                        tick_front.moveTo(sxa, sya)
                        tick_front.lineTo(sxb, syb)
                    else:
                        tick_back.moveTo(sxa, sya)
                        tick_back.lineTo(sxb, syb)

                painter.setBrush(Qt.NoBrush)
                painter.setPen(
                    QPen(QColor(215, 102, 10, min(255, int(40 * base_alpha))), 0.75, Qt.SolidLine, Qt.RoundCap)
                )
                painter.drawPath(tick_back)
                painter.setPen(
                    QPen(QColor(255, 212, 92, min(255, int(116 * base_alpha))), 0.90, Qt.SolidLine, Qt.RoundCap)
                )
                painter.drawPath(tick_front)

            # Racing orbital light streaks along the 3D shell (bright signature of thinking)
            streak_count = shell["streaks"]
            streak_boost = 0.48 + w_think * 0.62 + w_speak * 0.22 + e * 0.20
            streak_arc = 0.22 + w_think * 0.34
            for si in range(streak_count):
                head_ang = spin * (1.9 + w_think * 1.8) + si * (math.tau / streak_count) + idx * 1.15
                streak_pts: list[tuple[float, float]] = []
                head_z = 0.0
                head_scale = 1.0
                for step in range(10):
                    frac = step / 9.0
                    a_curr = head_ang - streak_arc * (1.0 - frac) * (1.0 if shell["spin"] >= 0 else -1.0)
                    x3, y3, z3 = self._rotate_3d(r * math.cos(a_curr), r * math.sin(a_curr), 0.0, rx, ry, rz)
                    sx, sy, zd, sc = self._project_3d(x3, y3, z3)
                    streak_pts.append((sx, sy))
                    if step == 9:
                        head_z = zd
                        head_scale = sc
                depth_vis = clamp((head_z + CORE_RADIUS * 1.3) / (2.6 * CORE_RADIUS), 0.30, 1.0)
                if w_think > 0.08 or e > 0.15:
                    st_path = _build_open_spline_path(streak_pts)
                    s_glow = QColor(255, 178, 38, min(255, int(52 * streak_boost * depth_vis)))
                    s_core = QColor(255, 246, 190, min(255, int(185 * streak_boost * depth_vis)))
                    self._draw_glow_path(painter, st_path, s_glow, s_core, 1.45 + w_think * 0.55, 3.2)
                bead_r = (5.2 + w_think * 4.4 + e * 2.2) * head_scale
                self._draw_sprite(
                    painter,
                    "gold_spark",
                    streak_pts[-1][0],
                    streak_pts[-1][1],
                    bead_r,
                    min(1.0, streak_boost) * depth_vis,
                )

        # Delicate luminous cyan-gold focus arcs during listening mode
        if w_listen > 0.01:
            self._render_listening_focus_rings(painter, t, w_listen, global_rx, global_ry)

    def _render_listening_focus_rings(
        self,
        painter: QPainter,
        t: float,
        w_listen: float,
        global_rx: float,
        global_ry: float,
    ) -> None:
        """
        Render delicate counter-rotating cyan-gold focus arcs for listening state.

        :param painter: Active QPainter in additive mode.
        :type painter: PySide6.QtGui.QPainter
        :param t: Animation time in seconds.
        :type t: float
        :param w_listen: Smooth listening state weight in [0.0, 1.0].
        :type w_listen: float
        :param global_rx: Global scene pitch angle in radians.
        :type global_rx: float
        :param global_ry: Global scene yaw angle in radians.
        :type global_ry: float

        **Usage example**::

            # Called internally by _render_holographic_shells
            pass
        """
        contract = 1.0 - 0.055 * (0.5 + 0.5 * math.sin(t * 2.8))
        focus_specs = [
            (1.26 * contract, 0.22, -0.18, 0.32, [(0.15, 1.55), (2.25, 3.65), (4.35, 5.75)], 1.35),
            (1.34 * contract, -0.30, 0.26, -0.24, [(0.60, 2.35), (3.75, 5.50)], 1.05),
        ]
        for r_mult, tx, ty, spin_rate, segs, width in focus_specs:
            r = CORE_RADIUS * r_mult
            spin = t * spin_rate
            rx = tx + global_rx * 0.35
            ry = ty + global_ry * 0.35
            for seg_start, seg_end in segs:
                span = seg_end - seg_start
                steps = 28
                pts: list[tuple[float, float]] = []
                for s_i in range(steps + 1):
                    ang = seg_start + (span * s_i / steps) + spin
                    x3, y3, z3 = self._rotate_3d(r * math.cos(ang), r * math.sin(ang), 0.0, rx, ry, 0.0)
                    sx, sy, _, _ = self._project_3d(x3, y3, z3)
                    pts.append((sx, sy))
                path = _build_open_spline_path(pts)
                glow_col = QColor(56, 189, 248, int(48 * w_listen))
                core_col = QColor(168, 232, 255, int(172 * w_listen))
                self._draw_glow_path(painter, path, glow_col, core_col, width, 3.6)

                lead_x, lead_y = pts[-1]
                self._draw_sprite(painter, "cyan_halo", lead_x, lead_y, 7.8, 0.70 * w_listen)

    def _render_energy_ribbons(
        self,
        painter: QPainter,
        t: float,
        e: float,
        weights: dict[str, float],
        global_rx: float,
        global_ry: float,
        global_rz: float,
    ) -> None:
        """
        Render Layer 3: graceful sweeping 3D golden energy ribbons with light comets.

        :param painter: Active QPainter in additive mode.
        :type painter: PySide6.QtGui.QPainter
        :param t: Animation time in seconds.
        :type t: float
        :param e: Smoothed energy level in [0.0, 1.0].
        :type e: float
        :param weights: Smoothly blended state weights.
        :type weights: dict[str, float]
        :param global_rx: Global scene pitch angle in radians.
        :type global_rx: float
        :param global_ry: Global scene yaw angle in radians.
        :type global_ry: float
        :param global_rz: Global scene roll angle in radians.
        :type global_rz: float

        **Usage example**::

            # Called internally by render_frame
            pass
        """
        w_think = weights["thinking"]
        w_speak = weights["speaking"]
        radius_scale = 1.0 + e * (0.08 + w_speak * 0.13)
        ribbon_alpha = 0.56 + e * 0.28 + w_think * 0.34 + w_speak * 0.18

        samples = 64
        for idx, rib in enumerate(self._ribbons):
            base_r = CORE_RADIUS * rib["radius"] * radius_scale
            rx = rib["tilt_x"] + global_rx * 0.60
            ry = rib["tilt_y"] + global_ry * 0.60 + t * rib["speed"] * (1.0 + w_think * 1.45)
            rz = global_rz * 0.45

            projected: list[tuple[float, float, float, float]] = []
            for s_i in range(samples):
                u = (math.tau * s_i) / samples
                lon = u + rib["phase"]
                lat = math.sin(u * rib["freq_v"] + t * (0.55 + w_think * 0.85) + idx) * rib["lat_amp"]
                clat = math.cos(lat)
                px = base_r * clat * math.cos(lon)
                py = base_r * math.sin(lat)
                pz = base_r * clat * math.sin(lon)
                x3, y3, z3 = self._rotate_3d(px, py, pz, rx, ry, rz)
                projected.append(self._project_3d(x3, y3, z3))

            pts_2d = [(pt[0], pt[1]) for pt in projected]
            ribbon_path = _build_closed_spline_path(pts_2d)
            glow_col = QColor(240, 114, 12, min(255, int(20 * ribbon_alpha)))
            core_col = QColor(
                255,
                min(255, int(196 + w_think * 32 + e * 22)),
                min(255, int(56 + w_think * 68 + e * 42)),
                min(255, int(68 * ribbon_alpha)),
            )
            self._draw_glow_path(painter, ribbon_path, glow_col, core_col, rib["width"], 2.8)

            # Traveling golden-white light comets gliding smoothly along the ribbon
            pulse_rate = rib["pulse_speed"] * (1.0 + w_think * 2.1 + w_speak * 0.65 + e * 0.55)
            for ci in range(2):
                head_f = ((t * pulse_rate + ci * 0.5 + idx * 0.23) % 1.0) * samples
                tail_len = 8 + int(w_think * 5)
                tail_pts: list[tuple[float, float]] = []
                for step in range(tail_len):
                    sample_idx = int(head_f - step) % samples
                    tail_pts.append((projected[sample_idx][0], projected[sample_idx][1]))
                tail_path = _build_open_spline_path(tail_pts)
                comet_boost = 0.62 + w_think * 0.58 + e * 0.28
                t_glow = QColor(255, 174, 34, min(255, int(52 * comet_boost)))
                t_core = QColor(255, 245, 185, min(255, int(170 * comet_boost)))
                self._draw_glow_path(painter, tail_path, t_glow, t_core, 1.30 + w_think * 0.45, 3.2)

                i0 = int(head_f) % samples
                i1 = (i0 + 1) % samples
                frac = head_f - math.floor(head_f)
                hx = lerp(projected[i0][0], projected[i1][0], frac)
                hy = lerp(projected[i0][1], projected[i1][1], frac)
                hz = lerp(projected[i0][2], projected[i1][2], frac)
                hscale = lerp(projected[i0][3], projected[i1][3], frac)
                depth_vis = clamp((hz + CORE_RADIUS) / (2.0 * CORE_RADIUS), 0.30, 1.0)
                spark_r = (5.8 + w_think * 4.2 + e * 2.5) * hscale
                self._draw_sprite(painter, "gold_spark", hx, hy, spark_r, min(1.0, comet_boost) * depth_vis)

    def _render_harmonic_wave_corona(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        t: float,
        e: float,
        weights: dict[str, float],
    ) -> None:
        """
        Render Layer 4: silky audio-reactive liquid-light harmonic wave corona.

        Uses low-frequency organic harmonic modulation and soft optical glow
        halos so voice amplitude blooms cleanly outward like projected liquid
        light rather than jagged ripples.

        :param painter: Active QPainter in additive mode.
        :type painter: PySide6.QtGui.QPainter
        :param cx: Canvas center X.
        :type cx: float
        :param cy: Canvas center Y.
        :type cy: float
        :param t: Animation time in seconds.
        :type t: float
        :param e: Smoothed audio energy in [0.0, 1.0].
        :type e: float
        :param weights: Smoothly blended state weights.
        :type weights: dict[str, float]

        **Usage example**::

            # Called internally by render_frame
            pass
        """
        w_listen = weights["listening"]
        w_think = weights["thinking"]
        w_speak = weights["speaking"]

        # Radiant acoustic solar ring-halo when speaking or high audio energy
        acoustic_energy = clamp(e * (0.45 + w_speak * 0.95), 0.0, 1.0)
        if acoustic_energy > 0.08:
            ring_outer = min(208.0, CORE_RADIUS * (1.28 + acoustic_energy * 0.44))
            ring_mid = clamp((ring_outer - 34.0) / ring_outer, 0.55, 0.85)
            ring_inner = clamp((ring_outer - 68.0) / ring_outer, 0.25, ring_mid - 0.05)
            halo_grad = QRadialGradient(cx, cy, ring_outer)
            h_alpha = int(58 * acoustic_energy)
            halo_grad.setColorAt(0.0, QColor(255, 160, 20, 0))
            halo_grad.setColorAt(ring_inner, QColor(255, 145, 18, 0))
            halo_grad.setColorAt(ring_mid, QColor(255, 198, 68, h_alpha))
            halo_grad.setColorAt(min(0.95, ring_mid + 0.07), QColor(255, 152, 24, int(h_alpha * 0.45)))
            halo_grad.setColorAt(1.0, QColor(220, 90, 0, 0))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QBrush(halo_grad))
            painter.drawEllipse(QRectF(cx - ring_outer, cy - ring_outer, ring_outer * 2.0, ring_outer * 2.0))

        # Three graceful liquid-light wave ribbons with balanced harmonic symmetry
        wave_specs = [
            (0.54, 0.84, 3, 5, 7, 1.0, 0.0, 1.15),
            (0.88, 0.74, 4, 6, 8, -0.82, 1.5, 1.05),
            (1.16, 0.64, 5, 7, 9, 0.62, 2.9, 0.95),
        ]

        samples = 84
        for idx, (r_ratio, alpha_scale, f1, f2, f3, dir_sign, phase_off, base_w) in enumerate(wave_specs):
            vis_gate = 0.22 + w_speak * 0.78 + w_listen * 0.28 + w_think * 0.22 + e * 0.42 if idx == 2 else 1.0
            expand = 1.0 + e * (0.08 + w_speak * 0.20) - w_listen * 0.03
            base_r = min(184.0, CORE_RADIUS * r_ratio * expand)
            amp_px = (
                1.0
                + w_listen * 1.1
                + w_think * 1.8
                + e * (2.6 + w_speak * 4.8)
            ) * (0.85 + 0.15 * idx)
            speed = (1.7 + w_think * 1.7 + w_speak * 2.1 + e * 1.8) * dir_sign

            pts: list[tuple[float, float]] = []
            for s_i in range(samples):
                ang = (math.tau * s_i) / samples
                harmonic = (
                    0.50 * math.sin(ang * f1 + t * speed + phase_off)
                    + 0.32 * math.sin(ang * f2 - t * speed * 1.29 + phase_off * 1.5)
                    + 0.18 * math.sin(ang * f3 + t * speed * 0.71 - phase_off)
                )
                r_curr = min(198.0, base_r + harmonic * amp_px)
                pts.append((cx + r_curr * math.cos(ang), cy + r_curr * math.sin(ang)))

            wave_path = _build_closed_spline_path(pts)
            intensity = alpha_scale * vis_gate * (0.34 + e * 0.48 + w_speak * 0.44 + w_think * 0.14)

            if idx == 2 and w_listen > 0.05:
                r_c = int(lerp(255.0, 138.0, w_listen * 0.78))
                g_c = int(lerp(186.0, 226.0, w_listen * 0.78))
                b_c = int(lerp(48.0, 255.0, w_listen * 0.88))
                g_r = int(lerp(255.0, 56.0, w_listen * 0.80))
                g_g = int(lerp(136.0, 189.0, w_listen * 0.80))
                g_col = QColor(g_r, g_g, b_c, min(255, int(44 * intensity)))
                c_col = QColor(r_c, g_c, b_c, min(255, int(118 * intensity)))
            else:
                g_col = QColor(255, int(136 + e * 44), int(18 + w_speak * 30), min(255, int(52 * intensity)))
                c_col = QColor(
                    255,
                    min(255, int(210 + e * 38)),
                    min(255, int(82 + e * 100 + w_speak * 46)),
                    min(255, int(128 * intensity)),
                )

            stroke_w = base_w * (1.0 + e * 0.35 + w_speak * 0.25)
            self._draw_glow_path(painter, wave_path, g_col, c_col, stroke_w, 5.2)

            # Secondary braided counter-phase gossamer wave during active speech
            if w_speak > 0.10 and idx >= 1:
                pts_braid: list[tuple[float, float]] = []
                for s_i in range(samples):
                    ang = (math.tau * s_i) / samples
                    harm_b = (
                        0.50 * math.sin(ang * f1 - t * speed * 1.12 + phase_off + 1.2)
                        + 0.32 * math.sin(ang * f2 + t * speed * 0.88 - phase_off)
                        + 0.18 * math.sin(ang * f3 - t * speed * 0.63 + phase_off)
                    )
                    r_b = min(200.0, base_r * 1.04 + harm_b * amp_px * 1.15)
                    pts_braid.append((cx + r_b * math.cos(ang), cy + r_b * math.sin(ang)))
                braid_path = _build_closed_spline_path(pts_braid)
                b_glow = QColor(255, 148, 22, min(255, int(36 * intensity * w_speak)))
                b_core = QColor(255, 228, 128, min(255, int(92 * intensity * w_speak)))
                self._draw_glow_path(painter, braid_path, b_glow, b_core, stroke_w * 0.72, 4.8)

    def _render_plasma_nucleus(
        self,
        painter: QPainter,
        cx: float,
        cy: float,
        t: float,
        e: float,
        weights: dict[str, float],
    ) -> None:
        """
        Render Layer 5: incandescent multi-pass plasma heart and inner gyro arcs.

        :param painter: Active QPainter in additive mode.
        :type painter: PySide6.QtGui.QPainter
        :param cx: Canvas center X.
        :type cx: float
        :param cy: Canvas center Y.
        :type cy: float
        :param t: Animation time in seconds.
        :type t: float
        :param e: Smoothed audio energy in [0.0, 1.0].
        :type e: float
        :param weights: Smoothly blended state weights.
        :type weights: dict[str, float]

        **Usage example**::

            # Called internally by render_frame
            pass
        """
        w_think = weights["thinking"]
        w_speak = weights["speaking"]

        heartbeat = 0.5 + 0.5 * math.sin(t * 3.4) * math.cos(t * 1.45)
        core_scale = 1.0 + e * (0.20 + w_speak * 0.24) + heartbeat * 0.06 + w_think * 0.08

        # Two crisp inner 3D golden iris rings orbiting the plasma heart
        inner_specs = [
            (0.25 * CORE_RADIUS * core_scale, 0.70, -0.42, t * (1.30 + w_think * 2.2)),
            (0.32 * CORE_RADIUS * core_scale, -0.62, 0.76, -t * (1.05 + w_think * 1.9)),
        ]
        for r_in, tx, ty, spin in inner_specs:
            pts: list[tuple[float, float]] = []
            for s_i in range(36):
                ang = (math.tau * s_i / 36) + spin
                x3, y3, z3 = self._rotate_3d(r_in * math.cos(ang), r_in * math.sin(ang), 0.0, tx, ty, spin * 0.22)
                sx, sy, _, _ = self._project_3d(x3, y3, z3)
                pts.append((sx, sy))
            path = _build_closed_spline_path(pts)
            g_col = QColor(255, 165, 30, min(255, int(48 + e * 58)))
            c_col = QColor(255, 240, 162, min(255, int(158 + e * 68)))
            self._draw_glow_path(painter, path, g_col, c_col, 1.05, 3.0)

        # Multi-pass additive plasma sprites for radiant incandescent heart
        self._draw_sprite(painter, "amber_glow", cx, cy, 88.0 * core_scale, 0.58 + e * 0.30 + w_speak * 0.10)
        self._draw_sprite(painter, "plasma_heart", cx, cy, 56.0 * core_scale, 0.90 + e * 0.10)
        self._draw_sprite(painter, "gold_spark", cx, cy, 27.0 * core_scale, 0.94)

        # Subtle cinema anamorphic optical shimmer across the incandescent heart
        painter.setPen(Qt.NoPen)
        flare_rx = (60.0 + e * 42.0 + w_speak * 26.0) * (0.94 + 0.06 * heartbeat)
        flare_ry = 4.8 + e * 3.2
        painter.save()
        painter.translate(cx, cy)
        painter.scale(1.0, flare_ry / max(1.0, flare_rx))
        flare_grad = QRadialGradient(0.0, 0.0, flare_rx)
        flare_alpha = min(255, int(46 + e * 54 + w_speak * 30 + w_think * 20))
        flare_grad.setColorAt(0.00, QColor(255, 250, 224, flare_alpha))
        flare_grad.setColorAt(0.28, QColor(255, 202, 96, int(flare_alpha * 0.58)))
        flare_grad.setColorAt(0.65, QColor(255, 134, 18, int(flare_alpha * 0.16)))
        flare_grad.setColorAt(1.00, QColor(255, 90, 0, 0))
        painter.setBrush(QBrush(flare_grad))
        painter.drawEllipse(QRectF(-flare_rx, -flare_rx, flare_rx * 2.0, flare_rx * 2.0))
        painter.restore()

    def _render_floating_motes(
        self,
        painter: QPainter,
        t: float,
        e: float,
        weights: dict[str, float],
        global_rx: float,
        global_ry: float,
        global_rz: float,
    ) -> None:
        """
        Render Layer 6: 3D orbiting luminous floating golden data motes.

        :param painter: Active QPainter in additive mode.
        :type painter: PySide6.QtGui.QPainter
        :param t: Animation time in seconds.
        :type t: float
        :param e: Smoothed audio energy in [0.0, 1.0].
        :type e: float
        :param weights: Smoothly blended state weights.
        :type weights: dict[str, float]
        :param global_rx: Global scene pitch angle in radians.
        :type global_rx: float
        :param global_ry: Global scene yaw angle in radians.
        :type global_ry: float
        :param global_rz: Global scene roll angle in radians.
        :type global_rz: float

        **Usage example**::

            # Called internally by render_frame
            pass
        """
        w_listen = weights["listening"]
        w_think = weights["thinking"]
        w_speak = weights["speaking"]
        orbit_mult = 1.0 + w_think * 1.45 + w_speak * 0.45
        radial_boost = 1.0 + e * (0.08 + w_speak * 0.16)

        for mote in self._motes:
            theta = mote["theta"] + t * mote["omega"] * orbit_mult
            phi = mote["phi"] + math.sin(t * mote["bob_freq"] + mote["phase"]) * 0.14
            r = mote["radius"] * radial_boost
            sphi = math.sin(phi)
            px = r * sphi * math.cos(theta)
            py = r * sphi * math.sin(theta)
            pz = r * math.cos(phi)

            x3, y3, z3 = self._rotate_3d(px, py, pz, global_rx * 0.45, global_ry * 0.45, global_rz * 0.35)
            sx, sy, zd, scale = self._project_3d(x3, y3, z3)

            if sx < 24.0 or sx > W - 24.0 or sy < 24.0 or sy > H - 24.0:
                continue

            depth_factor = clamp((zd + CORE_RADIUS * 1.4) / (2.8 * CORE_RADIUS), 0.18, 1.0)
            twinkle = 0.42 + 0.58 * (0.5 + 0.5 * math.sin(t * mote["twinkle_freq"] + mote["phase"]))
            opacity = depth_factor * twinkle * (0.56 + e * 0.34 + w_think * 0.18)
            sprite_r = mote["size"] * scale * (0.78 + depth_factor * 0.42) * (1.0 + e * 0.22)

            if mote["cyan_eligible"] and w_listen > 0.25:
                self._draw_sprite(painter, "cyan_halo", sx, sy, sprite_r * 1.15, opacity * w_listen * 0.85)
                self._draw_sprite(painter, "gold_spark", sx, sy, sprite_r * 0.82, opacity * (1.0 - w_listen * 0.55))
            else:
                self._draw_sprite(painter, "gold_spark", sx, sy, sprite_r, opacity)

    def render_frame(self, painter: QPainter, background: QColor | None = None) -> None:
        """
        Render the complete layered holographic frame onto a QPainter target.

        :param painter: Target QPainter bound to a widget or offscreen QImage.
        :type painter: PySide6.QtGui.QPainter
        :param background: Optional solid background color; defaults to transparent.
        :type background: PySide6.QtGui.QColor | None

        **Usage example**::

            img = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
            p = QPainter(img)
            widget.render_frame(p)
            p.end()
        """
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        painter.setCompositionMode(QPainter.CompositionMode_Source)
        if background is not None:
            painter.fillRect(QRectF(0.0, 0.0, float(W), float(H)), background)
        else:
            painter.fillRect(QRectF(0.0, 0.0, float(W), float(H)), Qt.transparent)

        with self._lock:
            t = self._t
            e = self._energy
            weights = dict(self._state_weights)
            pulse_prog = self._pulse_progress
            pulse_str = self._pulse_strength

        cx = W * 0.5
        cy = H * 0.5
        w_think = weights["thinking"]
        global_rx = 0.20 + 0.12 * math.sin(t * 0.22)
        global_ry = t * (0.26 + w_think * 0.40)
        global_rz = 0.10 * math.sin(t * 0.16)

        # Layer 1: Volumetric Solar Aura, Spherical Fresnel Rim, Listening Halo & Pulse
        self._render_volumetric_aura(painter, cx, cy, t, e, weights, pulse_prog, pulse_str)

        # True optical additive compositing for all luminous holographic layers
        painter.setCompositionMode(QPainter.CompositionMode_Plus)

        # Layer 1b: Suspended 3D Golden Volumetric Plasma Cloud
        self._render_volumetric_cloud(painter, t, e, weights, global_rx, global_ry, global_rz)

        # Layer 2: 3D Tilted Concentric Holographic Shell Rings & Bands
        self._render_holographic_shells(painter, t, e, weights, global_rx, global_ry, global_rz)

        # Layer 3: Graceful Sweeping 3D Golden Energy Ribbons & Light Comets
        self._render_energy_ribbons(painter, t, e, weights, global_rx, global_ry, global_rz)

        # Layer 4: Silky Audio-Reactive Liquid-Light Harmonic Wave Corona
        self._render_harmonic_wave_corona(painter, cx, cy, t, e, weights)

        # Layer 5: Incandescent Multi-Pass Plasma Nucleus
        self._render_plasma_nucleus(painter, cx, cy, t, e, weights)

        # Layer 6: Luminous Floating 3D Data Motes
        self._render_floating_motes(painter, t, e, weights, global_rx, global_ry, global_rz)

    def paintEvent(self, _) -> None:
        """
        Paint the holographic core onto the translucent floating window.

        :param _: Qt paint event.
        :type _: PySide6.QtGui.QPaintEvent

        **Usage example**::

            widget.update()
        """
        painter = QPainter(self)
        self.render_frame(painter)
        painter.end()


def render_state_preview(
    state: str,
    amplitude: float = 0.0,
    output_path: str | Path = "hologram_preview.png",
    time_offset: float = 1.75,
    background: QColor | None = None,
) -> Path:
    """
    Render a deterministic offscreen PNG preview of a specific hologram state.

    Safe to call under headless ``QT_QPA_PLATFORM=offscreen`` environments for
    automated testing and visual quality verification.

    :param state: Target hologram state from :data:`HOLOGRAM_STATES`.
    :type state: str
    :param amplitude: Simulated audio RMS amplitude clamped to [0.0, 1.0].
    :type amplitude: float
    :param output_path: Destination file path for the rendered PNG image.
    :type output_path: str | pathlib.Path
    :param time_offset: Animation clock timestamp in seconds.
    :type time_offset: float
    :param background: Optional opaque background color; defaults to transparent.
    :type background: PySide6.QtGui.QColor | None
    :return: Path to the saved PNG file.
    :rtype: pathlib.Path
    :raises ValueError: If ``state`` is not in :data:`HOLOGRAM_STATES`.
    :raises RuntimeError: If saving the rendered PNG image fails.

    **Usage example**::

        out = render_state_preview("speaking", amplitude=0.85, output_path="/tmp/speaking.png")
    """
    validated = validate_state(state)
    clamped_amp = clamp(amplitude, 0.0, 1.0)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    app = QApplication.instance()
    if app is None:
        app = QApplication([])

    widget = JarvisWidget(start_timer=False)
    widget.set_preview_snapshot(state=validated, amplitude=clamped_amp, time_offset=time_offset)

    image = QImage(W, H, QImage.Format_ARGB32_Premultiplied)
    image.fill(Qt.transparent)
    painter = QPainter(image)
    widget.render_frame(painter, background=background)
    painter.end()
    widget.close()

    if not image.save(str(dest), "PNG"):
        raise RuntimeError(f"Failed to save hologram preview image to {dest}")
    return dest


def _run_hologram_process(
    speaking_val,
    amp_val,
    state_val,
    pulse_val,
    pulse_seq,
    stop_evt,
    ready_evt,
) -> None:
    """
    Subprocess entry point hosting the PySide6 QApplication in process isolation.

    Respects any pre-configured ``QT_QPA_PLATFORM`` environment variable and only
    selects ``xcb`` automatically when ``DISPLAY`` is available, preserving
    reliable frameless positioning across X11 and Wayland/XWayland desktops.

    :param speaking_val: Shared boolean value for backward-compatible speaking state.
    :type speaking_val: multiprocessing.Value
    :param amp_val: Shared float value for clamped audio RMS amplitude.
    :type amp_val: multiprocessing.Value
    :param state_val: Shared integer code mapped via :data:`CODE_TO_STATE`.
    :type state_val: multiprocessing.Value
    :param pulse_val: Shared float value holding the latest pulse intensity.
    :type pulse_val: multiprocessing.Value
    :param pulse_seq: Shared integer sequence counter incremented per pulse.
    :type pulse_seq: multiprocessing.Value
    :param stop_evt: Event signaling clean shutdown of the Qt subprocess.
    :type stop_evt: multiprocessing.Event
    :param ready_evt: Event set once the widget is initialized and visible.
    :type ready_evt: multiprocessing.Event

    **Usage example**::

        # Invoked automatically by JarvisHologram.start()
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if "QT_QPA_PLATFORM" not in os.environ and os.environ.get("DISPLAY"):
        os.environ["QT_QPA_PLATFORM"] = "xcb"

    app = QApplication(sys.argv)
    widget = JarvisWidget()
    widget.show()
    ready_evt.set()

    last_pulse_seq = int(pulse_seq.value)
    timer = QTimer()

    def _sync() -> None:
        """
        Poll shared memory primitives and synchronize widget state and pulses.

        **Usage example**::

            # Connected automatically to the subprocess QTimer
            pass
        """
        nonlocal last_pulse_seq
        if stop_evt.is_set():
            timer.stop()
            widget.close()
            app.quit()
            return

        code = int(state_val.value)
        state_name = CODE_TO_STATE.get(code, "idle")
        if bool(speaking_val.value) and state_name != "speaking":
            state_name = "speaking"
        widget.set_state(state_name)
        widget.push_amplitude(float(amp_val.value))

        cur_seq = int(pulse_seq.value)
        if cur_seq != last_pulse_seq:
            last_pulse_seq = cur_seq
            widget.pulse(float(pulse_val.value))

    timer.timeout.connect(_sync)
    timer.start(22)
    app.exec()


@dataclass
class JarvisHologram:
    """
    Process-isolated controller for the J.A.R.V.I.S. holographic desktop widget.

    Communicates state transitions, audio RMS amplitudes, and radial pulse events
    to the dedicated PySide6 subprocess over lock-free shared-memory primitives.

    :param _ctx: Spawn multiprocessing context.
    :type _ctx: multiprocessing.context.BaseContext
    :param _speaking_val: Shared boolean flag for backward-compatible speaking toggle.
    :type _speaking_val: multiprocessing.Value
    :param _amp_val: Shared double holding clamped audio RMS amplitude in [0.0, 1.0].
    :type _amp_val: multiprocessing.Value
    :param _state_val: Shared integer holding the active state code.
    :type _state_val: multiprocessing.Value
    :param _pulse_val: Shared double holding the latest clamped pulse intensity.
    :type _pulse_val: multiprocessing.Value
    :param _pulse_seq: Shared integer incremented on every pulse invocation.
    :type _pulse_seq: multiprocessing.Value
    :param _stop_evt: Event triggering clean shutdown of the subprocess.
    :type _stop_evt: multiprocessing.Event
    :param _ready_evt: Event signaling widget readiness.
    :type _ready_evt: multiprocessing.Event
    :param _process: Background PySide6 subprocess handle.
    :type _process: multiprocessing.Process | None

    **Usage example**::

        hologram = JarvisHologram()
        hologram.start()
        hologram.set_state("thinking")
        hologram.pulse(0.9)
        hologram.stop()
    """

    _ctx: object = field(default=None, init=False)
    _speaking_val: object = field(default=None, init=False)
    _amp_val: object = field(default=None, init=False)
    _state_val: object = field(default=None, init=False)
    _pulse_val: object = field(default=None, init=False)
    _pulse_seq: object = field(default=None, init=False)
    _stop_evt: object = field(default=None, init=False)
    _ready_evt: object = field(default=None, init=False)
    _process: object = field(default=None, init=False)

    def __post_init__(self) -> None:
        """
        Allocate spawn-context multiprocessing synchronization primitives.

        **Usage example**::

            hologram = JarvisHologram()
        """
        self._ctx = mp.get_context("spawn")
        self._speaking_val = self._ctx.Value("b", False)
        self._amp_val = self._ctx.Value("d", 0.0)
        self._state_val = self._ctx.Value("i", STATE_TO_CODE["idle"])
        self._pulse_val = self._ctx.Value("d", 0.0)
        self._pulse_seq = self._ctx.Value("i", 0)
        self._stop_evt = self._ctx.Event()
        self._ready_evt = self._ctx.Event()

    def start(self) -> None:
        """
        Launch the background PySide6 hologram subprocess and wait until ready.

        **Usage example**::

            hologram = JarvisHologram()
            hologram.start()
        """
        if self._process is not None and self._process.is_alive():
            return
        self._stop_evt.clear()
        self._ready_evt.clear()
        self._process = self._ctx.Process(
            target=_run_hologram_process,
            args=(
                self._speaking_val,
                self._amp_val,
                self._state_val,
                self._pulse_val,
                self._pulse_seq,
                self._stop_evt,
                self._ready_evt,
            ),
            daemon=True,
        )
        self._process.start()
        self._ready_evt.wait(timeout=5.0)

    def stop(self) -> None:
        """
        Gracefully stop the background hologram subprocess.

        **Usage example**::

            hologram.stop()
        """
        if self._stop_evt:
            self._stop_evt.set()
        if self._process and self._process.is_alive():
            self._process.join(timeout=1.5)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1.0)
        self._process = None

    def set_state(self, state: str) -> None:
        """
        Transition the hologram to one of :data:`HOLOGRAM_STATES`.

        :param state: Target state name (``"idle"``, ``"listening"``, ``"thinking"``, or ``"speaking"``).
        :type state: str
        :raises ValueError: If ``state`` is not a recognized state name.

        **Usage example**::

            hologram.set_state("listening")
        """
        validated = validate_state(state)
        if self._state_val is not None:
            self._state_val.value = STATE_TO_CODE[validated]
        if self._speaking_val is not None:
            self._speaking_val.value = validated == "speaking"
        if validated != "speaking" and self._amp_val is not None:
            self._amp_val.value = 0.0

    def get_state(self) -> str:
        """
        Return the current hologram state name.

        :return: Active state name from :data:`HOLOGRAM_STATES`.
        :rtype: str

        **Usage example**::

            state = hologram.get_state()
        """
        if self._state_val is None:
            return "idle"
        return CODE_TO_STATE.get(int(self._state_val.value), "idle")

    def set_speaking(self, speaking: bool) -> None:
        """
        Backward-compatible helper toggling between ``"speaking"`` and ``"idle"``.

        :param speaking: True when speech playback is active; False otherwise.
        :type speaking: bool

        **Usage example**::

            hologram.set_speaking(True)
        """
        if bool(speaking):
            self.set_state("speaking")
        elif self.get_state() == "speaking":
            self.set_state("idle")
        elif self._speaking_val is not None:
            self._speaking_val.value = False

    def push_amplitude(self, rms: float) -> None:
        """
        Push a clamped audio RMS amplitude value to the hologram subprocess.

        :param rms: Audio RMS level clamped to [0.0, 1.0].
        :type rms: float

        **Usage example**::

            hologram.push_amplitude(0.42)
        """
        if self._amp_val is not None:
            self._amp_val.value = clamp(rms, 0.0, 1.0)

    def pulse(self, intensity: float = 0.8) -> None:
        """
        Trigger an energetic radial light pulse on the hologram.

        :param intensity: Pulse strength clamped to [0.0, 1.0].
        :type intensity: float

        **Usage example**::

            hologram.pulse(0.9)
        """
        clamped = clamp(intensity, 0.0, 1.0)
        if self._pulse_val is not None:
            self._pulse_val.value = clamped
        if self._pulse_seq is not None:
            self._pulse_seq.value = int(self._pulse_seq.value) + 1


def attach_to_tts(hologram: JarvisHologram, tts_instance) -> None:
    """
    Attach a :class:`JarvisHologram` controller to a TextToSpeech pipeline.

    :param hologram: Target hologram controller instance.
    :type hologram: JarvisHologram
    :param tts_instance: TextToSpeech instance exposing a ``hologram`` attribute.
    :type tts_instance: object

    **Usage example**::

        hologram = JarvisHologram()
        attach_to_tts(hologram, tts)
    """
    tts_instance.hologram = hologram


if __name__ == "__main__":
    holo = JarvisHologram()
    holo.start()
    try:
        holo.set_state("idle")
        time.sleep(2.5)
        holo.set_state("listening")
        holo.pulse(0.75)
        time.sleep(2.5)
        holo.set_state("thinking")
        time.sleep(2.5)
        holo.set_state("speaking")
        for step in range(200):
            holo.push_amplitude(abs(math.sin(step * 0.20)) * 0.85 + random.uniform(0.0, 0.10))
            time.sleep(0.025)
        holo.set_speaking(False)
        time.sleep(2.0)
    finally:
        holo.stop()
