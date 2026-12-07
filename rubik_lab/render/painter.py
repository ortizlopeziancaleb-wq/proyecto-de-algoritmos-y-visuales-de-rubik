"""Renderizador 3D por software con QPainter.

Se eligió QPainter (en lugar de OpenGL) porque funciona en cualquier equipo
sin depender de drivers de GPU, se puede probar sin pantalla y, gracias al
nivel de detalle, su coste depende de la resolución de pantalla y no de N:

* ``stickers``: un polígono por pegatina (N pequeños), con animación de giros
  por el algoritmo del pintor sobre los tres bloques convexos del giro.
* ``texture``: cada cara es una imagen submuestreada (≤ 256×256) proyectada
  con una transformación proyectiva (``QTransform.quadToQuad``). Un cubo de
  1000×1000×1000 se dibuja con el mismo coste que uno de 256.
* ``net``: red desplegada 2D.

La interfaz :class:`CubeRendererBase` permite añadir otro backend (p. ej.
OpenGL) sin tocar la interfaz gráfica.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPolygonF, QTransform

from rubik_engine.cube_geometry import NORMALS

from .camera import STICKER_RGB, Camera, DetailPolicy, face_quad, rotation_matrix, sticker_geometry

_BODY = QColor(18, 18, 22)
_CUT = QColor(35, 35, 40)
_QCOLORS = [QColor(int(r), int(g), int(b)) for r, g, b in STICKER_RGB]
_NORMALS = NORMALS.astype(float)


@dataclass
class TurnAnimation:
    axis: int
    lo: int
    hi: int
    angle: float  # grados actuales (positivo = horario visto desde +eje)


class CubeRendererBase:
    def paint(self, painter: QPainter, rect: QRectF, camera: Camera, data: Optional[np.ndarray], n: int,
              mode: str, animation: Optional[TurnAnimation] = None, overlay: Sequence[str] = ()) -> None:
        raise NotImplementedError


def _polygon(points: np.ndarray) -> QPolygonF:
    return QPolygonF([QPointF(float(x), float(y)) for x, y in points])


class PainterCubeRenderer(CubeRendererBase):
    def __init__(self, policy: Optional[DetailPolicy] = None):
        self.policy = policy or DetailPolicy()
        self._images: Dict[Tuple[int, int], QImage] = {}
        self._image_key: Optional[tuple] = None

    # ----------------------------------------------------------- texturas
    def set_texture_data(self, data: np.ndarray, key: tuple) -> None:
        """Construye las imágenes de las caras (solo si cambia ``key``)."""
        if key == self._image_key:
            return
        self._images.clear()
        rgb = STICKER_RGB[data]  # (6, m, m, 3)
        for f in range(6):
            face = np.ascontiguousarray(rgb[f])
            h, w = face.shape[:2]
            img = QImage(face.data, w, h, 3 * w, QImage.Format.Format_RGB888)
            self._images[(f, 0)] = img.copy()  # copia: los datos de numpy no viven
        self._image_key = key

    # --------------------------------------------------------------- paint
    def paint(self, painter, rect, camera, data, n, mode, animation=None, overlay=()):
        painter.save()
        painter.fillRect(rect, QColor(40, 44, 52))
        if data is None:
            painter.setPen(QColor(200, 200, 200))
            painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "Genere un cubo para empezar")
            painter.restore()
            return
        w, h = int(rect.width()), int(rect.height())
        if mode == "net":
            self._paint_net(painter, rect, data)
        elif mode == "stickers":
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, n <= 12)
            self._paint_stickers(painter, camera, data, n, w, h, animation)
        else:
            self._paint_textures(painter, camera, w, h)
        painter.setPen(QColor(230, 230, 230))
        y = 18
        for line in overlay:
            painter.drawText(QPointF(10, y), line)
            y += 16
        painter.restore()

    # ------------------------------------------------------------ pegatinas
    def _paint_stickers(self, p: QPainter, cam: Camera, data, n, w, h, anim: Optional[TurnAnimation]):
        corners, normals, layers = sticker_geometry(n)
        view = cam.view_dir_world()
        if anim is None:
            boxes = [(0, n - 1, np.eye(3), None)]
        else:
            boxes = []
            if anim.lo > 0:
                boxes.append((0, anim.lo - 1, np.eye(3), anim.axis))
            boxes.append((anim.lo, anim.hi, rotation_matrix(anim.axis, anim.angle), anim.axis))
            if anim.hi < n - 1:
                boxes.append((anim.hi + 1, n - 1, np.eye(3), anim.axis))
        axis = anim.axis if anim else 0
        drawn = []
        for lo, hi, rot, ax in boxes:
            a = ax if ax is not None else 0
            vlo, vhi = -1 + 2 * lo / n, -1 + 2 * (hi + 1) / n
            center = np.zeros(3)
            center[a] = (vlo + vhi) / 2 if ax is not None else 0.0
            depth = float((rot @ center) @ cam.view_matrix().T[:, 2]) if ax is not None else 0.0
            drawn.append((depth, lo, hi, rot, ax))
        drawn.sort(key=lambda t: t[0])  # del más lejano al más cercano
        pen = QPen(Qt.PenStyle.NoPen)
        p.setPen(pen)
        for _, lo, hi, rot, ax in drawn:
            self._paint_box_body(p, cam, w, h, lo, hi, rot, ax if ax is not None else axis, n, view)
            if ax is None:
                mask = np.ones((6, n, n), dtype=bool)
            else:
                lay = layers[ax]
                mask = (lay >= lo) & (lay <= hi)
            for f in range(6):
                nrm = rot @ normals[f]
                if nrm @ view <= 1e-6:
                    continue
                sel = mask[f]
                if not sel.any():
                    continue
                pts = corners[f][sel] @ rot.T  # (k, 4, 3)
                xy, _ = cam.project(pts, w, h)
                cols = data[f][sel]
                for poly, c in zip(xy, cols):
                    p.setBrush(_QCOLORS[int(c)])
                    p.drawPolygon(_polygon(poly))

    def _paint_box_body(self, p, cam, w, h, lo, hi, rot, axis, n, view):
        lo_v = np.array([-1.0, -1.0, -1.0])
        hi_v = np.array([1.0, 1.0, 1.0])
        lo_v[axis] = -1 + 2 * lo / n
        hi_v[axis] = -1 + 2 * (hi + 1) / n
        for ax in range(3):
            for sign in (-1, 1):
                nrm = np.zeros(3)
                nrm[ax] = sign
                if (rot @ nrm) @ view <= 1e-6:
                    continue
                o1, o2 = [i for i in range(3) if i != ax]
                quad = []
                for a_, b_ in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    v = np.zeros(3)
                    v[ax] = hi_v[ax] if sign > 0 else lo_v[ax]
                    v[o1] = hi_v[o1] if a_ else lo_v[o1]
                    v[o2] = hi_v[o2] if b_ else lo_v[o2]
                    quad.append(v)
                xy, _ = cam.project(np.array(quad) @ rot.T, w, h)
                interior = ax == axis and not ((sign < 0 and lo == 0) or (sign > 0 and hi == n - 1))
                p.setBrush(_CUT if interior else _BODY)
                p.drawPolygon(_polygon(xy))

    # ------------------------------------------------------------ texturas
    def _paint_textures(self, p: QPainter, cam: Camera, w, h):
        view = cam.view_dir_world()
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        for f in range(6):
            if _NORMALS[f] @ view <= 1e-6:
                continue
            img = self._images.get((f, 0))
            if img is None:
                continue
            xy, _ = cam.project(face_quad(f), w, h)
            dst = _polygon(xy)
            src = QPolygonF([QPointF(0, 0), QPointF(img.width(), 0), QPointF(img.width(), img.height()),
                             QPointF(0, img.height())])
            t = QTransform()
            if not QTransform.quadToQuad(src, dst, t):
                continue
            p.save()
            p.setTransform(t, True)
            p.drawImage(QPointF(0, 0), img)
            p.restore()
            p.setPen(QPen(_BODY, 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(dst)

    # ------------------------------------------------------------- red 2D
    def _paint_net(self, p: QPainter, rect: QRectF, data: np.ndarray):
        # Disposición:   . U . .
        #                L F R B
        #                . D . .
        pos = {0: (1, 0), 4: (0, 1), 2: (1, 1), 1: (2, 1), 5: (3, 1), 3: (1, 2)}
        cell = min(rect.width() / 4.2, rect.height() / 3.2)
        ox = rect.x() + (rect.width() - 4 * cell) / 2
        oy = rect.y() + (rect.height() - 3 * cell) / 2
        m = data.shape[1]
        rgb = STICKER_RGB[data]
        for f, (cx, cy) in pos.items():
            face = np.ascontiguousarray(rgb[f])
            img = QImage(face.data, m, m, 3 * m, QImage.Format.Format_RGB888).copy()
            target = QRectF(ox + cx * cell + 2, oy + cy * cell + 2, cell - 4, cell - 4)
            p.drawImage(target, img)
            if m <= 32:
                p.setPen(QPen(_BODY, 1))
                step = target.width() / m
                for i in range(m + 1):
                    p.drawLine(QPointF(target.left() + i * step, target.top()),
                               QPointF(target.left() + i * step, target.bottom()))
                    p.drawLine(QPointF(target.left(), target.top() + i * step),
                               QPointF(target.right(), target.top() + i * step))


def render_to_image(data: Optional[np.ndarray], n: int, mode: str, width: int = 400, height: int = 400,
                    camera: Optional[Camera] = None, animation: Optional[TurnAnimation] = None) -> QImage:
    """Dibuja el cubo en una imagen (pruebas, capturas, informes)."""
    img = QImage(width, height, QImage.Format.Format_RGB32)
    renderer = PainterCubeRenderer()
    if data is not None and mode == "texture":
        renderer.set_texture_data(data, ("img", id(data)))
    p = QPainter(img)
    renderer.paint(p, QRectF(0, 0, width, height), camera or Camera(), data, n, mode, animation)
    p.end()
    return img
