"""Modelo geométrico 3D del cubo N×N×N.

Es la única fuente de verdad para movimientos y piezas.

Sistema de coordenadas
----------------------
* Ejes: ``x`` hacia R, ``y`` hacia U, ``z`` hacia F.
* Las posiciones de cubitos usan enteros centrados con paso 2:
  ``-(N-1), -(N-3), …, N-1``. Así N par e impar se tratan igual.
* Cada pegatina tiene una posición (la del cubito) y una normal (su cara).

Disposición de cada cara (vista desde fuera, como en la red de Kociemba)
------------------------------------------------------------------------
* U: fila 0 junto a B, columna 0 junto a L.
* R: fila 0 junto a U, columna 0 junto a F.
* F: fila 0 junto a U, columna 0 junto a L.
* D: fila 0 junto a F, columna 0 junto a L.
* L: fila 0 junto a U, columna 0 junto a B.
* B: fila 0 junto a U, columna 0 junto a R.

Índice plano de una pegatina: ``cara·N² + fila·N + columna``.

Rotaciones
----------
Un cuarto de vuelta "positivo" sobre un eje es el giro horario visto desde el
extremo positivo del eje (el sentido de R, U y F respectivamente).
"""

from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

FACE_NAMES = "URFDLB"
U, R, F, D, L, B = range(6)
FACE_INDEX = {name: i for i, name in enumerate(FACE_NAMES)}

#: Normal exterior de cada cara.
NORMALS = np.array(
    [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]], dtype=np.int64
)
#: Esquina (fila 0, columna 0) de cada cara, en unidades de (N-1).
ORIGINS = np.array(
    [[-1, 1, -1], [1, 1, 1], [-1, 1, 1], [-1, -1, 1], [-1, 1, -1], [1, 1, -1]], dtype=np.int64
)
#: Dirección en la que crece la fila (en unidades de 2).
ROW_DIRS = np.array(
    [[0, 0, 1], [0, -1, 0], [0, -1, 0], [0, 0, -1], [0, -1, 0], [0, -1, 0]], dtype=np.int64
)
#: Dirección en la que crece la columna (en unidades de 2).
COL_DIRS = np.array(
    [[1, 0, 0], [0, 0, -1], [1, 0, 0], [1, 0, 0], [0, 0, 1], [-1, 0, 0]], dtype=np.int64
)

#: Eje (0=x, 1=y, 2=z) y signo de cada cara.
AXIS_OF_FACE = (1, 0, 2, 1, 0, 2)
SIGN_OF_FACE = (1, 1, 1, -1, -1, -1)
#: Cara positiva de cada eje.
POSITIVE_FACE = {0: R, 1: U, 2: F}
NEGATIVE_FACE = {0: L, 1: D, 2: B}
OPPOSITE = (D, L, B, U, R, F)

# Normal -> cara (clave (nx+1)*9 + (ny+1)*3 + (nz+1)).
_NORMAL_KEY = np.array([9, 3, 1], dtype=np.int64)
_NORMAL_TO_FACE = np.full(27, -1, dtype=np.int64)
for _f in range(6):
    _NORMAL_TO_FACE[int((NORMALS[_f] + 1) @ _NORMAL_KEY)] = _f

# Matrices de cuarto de vuelta positivo (horario visto desde +eje).
_QUARTER = {
    0: np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], dtype=np.int64),  # (x,y,z)->(x,z,-y)
    1: np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=np.int64),  # (x,y,z)->(-z,y,x)
    2: np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype=np.int64),  # (x,y,z)->(y,-x,z)
}
ROTATIONS = {
    axis: [np.linalg.matrix_power(m, q).astype(np.int64) for q in range(4)]
    for axis, m in _QUARTER.items()
}


def index_dtype(n: int):
    """Tipo entero suficiente para indexar 6·N² pegatinas."""
    return np.int32 if 6 * n * n < 2**31 else np.int64


def flat_index(n: int, face: int, row, col):
    return face * n * n + row * n + col


def sticker_coords(n: int, idx: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(cara, posición, normal) de cada índice plano en ``idx``."""
    idx = np.asarray(idx, dtype=np.int64)
    nn = n * n
    f = idx // nn
    rem = idx - f * nn
    r = rem // n
    c = rem - r * n
    pos = ORIGINS[f] * (n - 1) + 2 * r[..., None] * ROW_DIRS[f] + 2 * c[..., None] * COL_DIRS[f]
    return f, pos, NORMALS[f]


def sticker_index(n: int, pos: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Índice plano a partir de posición y normal (inversa de :func:`sticker_coords`)."""
    pos = np.asarray(pos, dtype=np.int64)
    normal = np.asarray(normal, dtype=np.int64)
    f = _NORMAL_TO_FACE[(normal + 1) @ _NORMAL_KEY]
    if np.any(f < 0):
        raise ValueError("normal no válida")
    rel = pos - ORIGINS[f] * (n - 1)
    r = (rel * ROW_DIRS[f]).sum(axis=-1) // 2
    c = (rel * COL_DIRS[f]).sum(axis=-1) // 2
    return f * n * n + r * n + c


def layer_coordinate(n: int, layer: int) -> int:
    """Coordenada de la capa ``layer`` (0..N-1, contada desde el lado negativo)."""
    return -(n - 1) + 2 * layer


def slice_stickers(n: int, axis: int, layer: int) -> np.ndarray:
    """Índices planos de las pegatinas que pertenecen a la capa dada."""
    if not 0 <= layer < n:
        raise ValueError(f"capa {layer} fuera de rango para N={n}")
    v = layer_coordinate(n, layer)
    nn = n * n
    parts = []
    ar = np.arange(n, dtype=np.int64)
    for f in range(6):
        o = int(ORIGINS[f][axis]) * (n - 1)
        if NORMALS[f][axis] != 0:
            if o == v:
                parts.append(f * nn + np.arange(nn, dtype=np.int64))
        elif ROW_DIRS[f][axis] != 0:
            row = (v - o) * int(ROW_DIRS[f][axis]) // 2
            parts.append(f * nn + row * n + ar)
        else:
            col = (v - o) * int(COL_DIRS[f][axis]) // 2
            parts.append(f * nn + ar * n + col)
    if n == 1:
        # Para N=1 todas las pegatinas comparten el único cubito.
        return np.arange(6, dtype=np.int64)
    return np.unique(np.concatenate(parts))


def ring_stickers(n: int, axis: int, layer: int) -> np.ndarray:
    """Pegatinas de la capa que están en las 4 caras laterales (sin la cara
    perpendicular al eje). Son 4·N índices, ordenados."""
    if not 0 <= layer < n:
        raise ValueError(f"capa {layer} fuera de rango para N={n}")
    v = layer_coordinate(n, layer)
    nn = n * n
    parts = []
    ar = np.arange(n, dtype=np.int64)
    for f in range(6):
        if NORMALS[f][axis] != 0:
            continue
        o = int(ORIGINS[f][axis]) * (n - 1)
        if ROW_DIRS[f][axis] != 0:
            row = (v - o) * int(ROW_DIRS[f][axis]) // 2
            parts.append(f * nn + row * n + ar)
        else:
            col = (v - o) * int(COL_DIRS[f][axis]) // 2
            parts.append(f * nn + ar * n + col)
    return np.sort(np.concatenate(parts))


def outer_face_of_layer(n: int, axis: int, layer: int):
    """Cara perpendicular al eje que pertenece a la capa (o ``None``)."""
    v = layer_coordinate(n, layer)
    for f in range(6):
        if NORMALS[f][axis] != 0 and int(ORIGINS[f][axis]) * (n - 1) == v:
            return f
    return None


_FACE_ROT_K: dict = {}


def face_rotation_k(face: int, axis: int, q: int) -> int:
    """``k`` tal que, al girar ``q`` cuartos la capa exterior que contiene
    ``face``, la cara queda como ``np.rot90(cara, k)``.

    Se deduce del propio modelo geométrico (:func:`image_of`) con N=3; el
    resultado no depende de N porque la rotación es lineal.
    """
    key = (face, axis, q % 4)
    k = _FACE_ROT_K.get(key)
    if k is None:
        n = 3
        layer = 0 if (int(ORIGINS[face][axis]) * (n - 1)) == -(n - 1) else n - 1
        src = face * 9 + np.arange(9)
        dst = image_of(n, src, axis, (layer,), q)
        before = np.arange(9).reshape(3, 3)
        after = np.empty(9, dtype=np.int64)
        after[dst - face * 9] = before.reshape(-1)
        after = after.reshape(3, 3)
        for cand in range(4):
            if np.array_equal(np.rot90(before, cand), after):
                k = cand
                break
        else:  # pragma: no cover - imposible con una geometría correcta
            raise AssertionError("rotación de cara no reconocida")
        _FACE_ROT_K[key] = k
    return k


def image_of(n: int, idx: np.ndarray, axis: int, layers: Iterable[int], q: int) -> np.ndarray:
    """Posición de destino de cada pegatina de ``idx`` al girar ``q`` cuartos
    positivos las capas ``layers`` del eje ``axis``."""
    idx = np.asarray(idx, dtype=np.int64)
    q %= 4
    if q == 0 or idx.size == 0:
        return idx.copy()
    _, pos, nrm = sticker_coords(n, idx)
    layer_of = (pos[..., axis] + (n - 1)) // 2
    mask = np.isin(layer_of, np.fromiter(layers, dtype=np.int64))
    if not mask.any():
        return idx.copy()
    m = ROTATIONS[axis][q]
    pos = pos.copy()
    nrm = nrm.copy()
    pos[mask] = pos[mask] @ m.T
    nrm[mask] = nrm[mask] @ m.T
    return sticker_index(n, pos, nrm)


def face_of_index(n: int, idx):
    return np.asarray(idx) // (n * n)
