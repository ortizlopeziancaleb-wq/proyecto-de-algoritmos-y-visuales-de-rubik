"""Widget de visualización del cubo (motor visual).

* Rotación de cámara arrastrando con el ratón, zoom con la rueda.
* Animación de los giros (N pequeños) a partir de los eventos del entorno:
  el widget mantiene su propia copia de visualización del estado y le aplica
  cada giro con el motor de movimientos al terminar la animación. Si se
  acumulan demasiados giros se resincroniza con el estado real.
* Niveles de detalle: pegatinas, texturas submuestreadas o red 2D.
* Modo rendimiento: sin animaciones y refresco limitado.
"""

from __future__ import annotations

import time
from typing import List, Optional

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QWidget

from rubik_engine import parse_moves
from rubik_engine.cube_moves import get_engine

from ..render.camera import Camera, DetailPolicy, move_axis_layers
from ..render.painter import PainterCubeRenderer, TurnAnimation


class CubeView(QWidget):
    fpsChanged = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(360, 320)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.camera = Camera()
        self.policy = DetailPolicy()
        self.renderer = PainterCubeRenderer(self.policy)
        self.env = None
        self.performance_mode = False
        self.animations_enabled = True
        self.anim_speed = 4.0  # giros por segundo durante la animación
        self.view_mode = "3d"  # "3d" | "net"
        self._display = None  # CubeState de visualización (modo pegatinas)
        self._sample = None  # array submuestreado (modo texturas)
        self._display_seq = 0
        self._display_version = -1
        self._queue: List = []
        self._anim: Optional[TurnAnimation] = None
        self._anim_move = None
        self._anim_target = 90.0
        self._last_tick = time.monotonic()
        self._last_refresh = 0.0
        self._drag = None
        self.last_move_text = ""
        self._frames = 0
        self._fps_t0 = time.monotonic()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.timer.start(33)

    # -------------------------------------------------------------- datos
    def set_environment(self, env) -> None:
        self.env = env
        self._queue.clear()
        self._anim = None
        self._display = None
        self._sample = None
        self._display_version = -1
        self._resync()
        self.update()

    def set_performance_mode(self, on: bool) -> None:
        self.performance_mode = on
        self._queue.clear()
        self._anim = None
        self._resync()

    def _mode(self) -> str:
        if self.view_mode == "net":
            return "net"
        return self.policy.mode(self.env.n, self.performance_mode) if self.env else "stickers"

    def _resync(self) -> None:
        env = self.env
        if env is None:
            return
        with env.lock:
            mode = self._mode()
            if mode == "stickers" or (mode == "net" and env.n <= self.policy.texture_max):
                self._display = env.state_copy()
                self._sample = None
            else:
                self._display = None
                self._sample = env.sample_faces(self.policy.texture_max)
                self.renderer.set_texture_data(self._sample, ("v", id(env), env.version))
            self._display_seq = env.last_event_seq
            self._display_version = env.version
        self._last_refresh = time.monotonic()

    # ---------------------------------------------------------- animación
    def _tick(self) -> None:
        now = time.monotonic()
        dt = now - self._last_tick
        self._last_tick = now
        env = self.env
        if env is None:
            return
        mode = self._mode()
        animate = (mode == "stickers" and self.animations_enabled
                   and self.policy.can_animate(env.n, self.performance_mode))
        if animate:
            self._pull_events()
            if self._anim is None and self._queue:
                self._start_next()
            if self._anim is not None:
                step = 90.0 * self.anim_speed * dt
                sign = 1 if self._anim_target > 0 else -1
                self._anim.angle += sign * step
                if abs(self._anim.angle) >= abs(self._anim_target):
                    self._finish_anim()
                self.update()
                return
        if env.version != self._display_version:
            period = 1.0 if self.performance_mode else (0.1 if mode == "texture" else 0.0)
            if now - self._last_refresh >= period:
                self._resync()
                self.update()

    def _pull_events(self) -> None:
        try:
            events = self.env.events_since(self._display_seq)
        except LookupError:
            self._queue.clear()
            self._anim = None
            self._resync()
            return
        if events:
            self._queue.extend(events)
            self._display_seq = events[-1].seq
        if len(self._queue) > 60:  # demasiado rápido para animar: se salta al estado real
            self._queue.clear()
            self._anim = None
            self._resync()

    def _start_next(self) -> None:
        ev = self._queue.pop(0)
        try:
            mv = parse_moves(ev.action, self.env.n)[0]
        except Exception:
            self._resync()
            return
        axis, layers, q = move_axis_layers(mv.face, mv.start, mv.end, mv.turns, self.env.n)
        self._anim = TurnAnimation(axis, min(layers), max(layers), 0.0)
        self._anim_target = {1: 90.0, 2: 180.0, 3: -90.0}[q] if q else 0.0
        self._anim_move = (mv, ev.version)
        self.last_move_text = ev.action
        if q == 0:
            self._finish_anim()

    def _finish_anim(self) -> None:
        mv, version = self._anim_move
        if self._display is not None:
            get_engine(self.env.n).apply_move(self._display.data, mv)
        self._display_version = version
        self._anim = None
        self._anim_move = None

    # -------------------------------------------------------------- pintar
    def paintEvent(self, event):  # noqa: N802 (API de Qt)
        p = QPainter(self)
        env = self.env
        mode = self._mode() if env else "stickers"
        data = None
        if env is not None:
            data = self._display.data if self._display is not None else self._sample
        overlay = []
        if env is not None:
            lod = {"stickers": "pegatinas", "texture": "texturas", "net": "red 2D"}[mode]
            info = f"{env.n}×{env.n}×{env.n}  ·  detalle: {lod}"
            if mode == "texture" and env.n > self.policy.texture_max:
                info += f" (muestreo {self.policy.texture_max}/{env.n})"
            if self.performance_mode:
                info += "  ·  MODO RENDIMIENTO"
            overlay.append(info)
            if self.last_move_text:
                overlay.append(f"último giro: {self.last_move_text}")
        self.renderer.paint(p, QRectF(self.rect()), self.camera, data, env.n if env else 0, mode,
                            self._anim, overlay)
        p.end()
        self._frames += 1
        now = time.monotonic()
        if now - self._fps_t0 >= 1.0:
            self.fpsChanged.emit(self._frames / (now - self._fps_t0))
            self._frames = 0
            self._fps_t0 = now

    # -------------------------------------------------------------- ratón
    def mousePressEvent(self, e):  # noqa: N802
        self._drag = e.position()

    def mouseMoveEvent(self, e):  # noqa: N802
        if self._drag is not None:
            d = e.position() - self._drag
            self._drag = e.position()
            self.camera.rotate(d.x() * 0.5, d.y() * 0.5)
            self.update()

    def mouseReleaseEvent(self, e):  # noqa: N802
        self._drag = None

    def wheelEvent(self, e):  # noqa: N802
        self.camera.zoom_by(1.1 if e.angleDelta().y() > 0 else 1 / 1.1)
        self.update()

    def keyPressEvent(self, e):  # noqa: N802
        k = e.key()
        if k == Qt.Key.Key_Left:
            self.camera.rotate(-10, 0)
        elif k == Qt.Key.Key_Right:
            self.camera.rotate(10, 0)
        elif k == Qt.Key.Key_Up:
            self.camera.rotate(0, -10)
        elif k == Qt.Key.Key_Down:
            self.camera.rotate(0, 10)
        elif k in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.camera.zoom_by(1.1)
        elif k == Qt.Key.Key_Minus:
            self.camera.zoom_by(1 / 1.1)
        else:
            super().keyPressEvent(e)
            return
        self.update()

    def reset_camera(self) -> None:
        self.camera.reset()
        self.update()

    def set_view_mode(self, mode: str) -> None:
        self.view_mode = mode
        self._queue.clear()
        self._anim = None
        self._resync()
        self.update()
