"""Matemática del motor visual (sin dependencias gráficas; se prueba aparte).

* Cámara orbital (guiñada, cabeceo, zoom) con proyección en perspectiva.
* Geometría de pegatinas de un cubo N×N×N en [-1, 1]³ siguiendo la misma
  disposición de caras que ``rubik_engine`` (ver ``docs/API.md``).
* Política de nivel de detalle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Tuple

import numpy as np

from rubik_engine.cube_geometry import AXIS_OF_FACE, COL_DIRS, NORMALS, ORIGINS, ROW_DIRS, SIGN_OF_FACE

#: Colores (RGB) por color de pegatina 0..5 = U R F D L B.
STICKER_RGB = np.array([
    [245, 245, 245],  # U blanco
    [200, 30, 40],    # R rojo
    [20, 155, 70],    # F verde
    [250, 210, 30],   # D amarillo
    [255, 120, 20],   # L naranja
    [25, 80, 200],    # B azul
], dtype=np.uint8)


@dataclass
class Camera:
    yaw: float = -35.0  # grados, alrededor de Y
    pitch: float = 28.0  # grados, alrededor de X
    zoom: float = 1.0
    distance: float = 7.0

    def rotate(self, dyaw: float, dpitch: float) -> None:
        self.yaw = (self.yaw + dyaw) % 360.0
        self.pitch = max(-89.0, min(89.0, self.pitch + dpitch))

    def zoom_by(self, factor: float) -> None:
        self.zoom = max(0.2, min(8.0, self.zoom * factor))

    def reset(self) -> None:
        self.yaw, self.pitch, self.zoom = -35.0, 28.0, 1.0

    def view_matrix(self) -> np.ndarray:
        cy, sy = math.cos(math.radians(self.yaw)), math.sin(math.radians(self.yaw))
        cp, sp = math.cos(math.radians(self.pitch)), math.sin(math.radians(self.pitch))
        ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
        rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return rx @ ry

    def project(self, pts: np.ndarray, width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
        """Proyecta puntos (…, 3) del mundo. Devuelve (xy en píxeles, profundidad z)."""
        v = pts @ self.view_matrix().T
        scale = 0.28 * min(width, height) * self.zoom
        persp = self.distance / (self.distance - v[..., 2])
        x = width / 2 + v[..., 0] * persp * scale
        y = height / 2 - v[..., 1] * persp * scale
        return np.stack([x, y], axis=-1), v[..., 2]

    def view_dir_world(self) -> np.ndarray:
        """Vector hacia el observador en coordenadas del mundo (para culling)."""
        return self.view_matrix().T @ np.array([0.0, 0.0, 1.0])


def rotation_matrix(axis: int, angle_deg: float) -> np.ndarray:
    """Rotación positiva = horario visto desde +eje (convención del motor)."""
    a = math.radians(-angle_deg)
    c, s = math.cos(a), math.sin(a)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@lru_cache(maxsize=8)
def sticker_geometry(n: int, gap: float = 0.08):
    """Esquinas (6, n, n, 4, 3), normales (6, 3) y capa de cada pegatina por eje
    (3, 6, n, n). El cubo ocupa [-1, 1]³."""
    o = ORIGINS.astype(float)
    rd = ROW_DIRS.astype(float)
    cd = COL_DIRS.astype(float)
    step = 2.0 / n
    r = np.arange(n, dtype=float)
    corners = np.zeros((6, n, n, 4, 3))
    inset = gap * step / 2
    offsets = [(inset, inset), (inset, step - inset), (step - inset, step - inset), (step - inset, inset)]
    for f in range(6):
        base = o[f][None, None, :] + (r[:, None, None] * step) * rd[f] + (r[None, :, None] * step) * cd[f]
        for k, (dr, dc) in enumerate(offsets):
            corners[f, :, :, k, :] = base + dr * rd[f] + dc * cd[f]
    centers = corners.mean(axis=3)
    # Capa (0..n-1 desde el lado negativo) de cada pegatina en cada eje.
    inner = centers - NORMALS.astype(float)[:, None, None, :] * 1e-6
    layers = np.clip(np.floor((inner + 1.0) / step), 0, n - 1).astype(np.int32)
    layers = np.moveaxis(layers, -1, 0)  # (3, 6, n, n)
    return corners, NORMALS.astype(float), layers


def face_quad(face: int) -> np.ndarray:
    """Las 4 esquinas de una cara completa (para el modo de texturas)."""
    o = ORIGINS[face].astype(float)
    rd = ROW_DIRS[face].astype(float) * 2
    cd = COL_DIRS[face].astype(float) * 2
    # Orden: (fila0,col0), (fila0,colN), (filaN,colN), (filaN,col0)
    return np.array([o, o + cd, o + cd + rd, o + rd])


@dataclass(frozen=True)
class DetailPolicy:
    """Umbrales del nivel de detalle."""

    sticker_max_n: int = 24  # pegatinas individuales hasta este N
    animate_max_n: int = 16  # animación de giros hasta este N
    texture_max: int = 256  # resolución máxima de textura por cara

    def mode(self, n: int, performance: bool = False) -> str:
        if performance:
            return "texture"
        return "stickers" if n <= self.sticker_max_n else "texture"

    def can_animate(self, n: int, performance: bool = False) -> bool:
        return not performance and n <= self.animate_max_n

    def sample_step(self, n: int) -> int:
        return max(1, -(-n // self.texture_max))


def move_axis_layers(face: str, start: int, end: int, turns: int, n: int):
    """(eje, capas desde el lado negativo, cuartos positivos) de un giro (misma
    convención que ``rubik_engine.Move.axis_layers``)."""
    f = "URFDLB".index(face)
    axis = AXIS_OF_FACE[f]
    if SIGN_OF_FACE[f] > 0:
        return axis, list(range(n - end, n - start + 1)), turns
    return axis, list(range(start - 1, end)), (4 - turns) % 4
