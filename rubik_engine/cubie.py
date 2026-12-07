"""Modelo de cubitos (permutación + orientación) al estilo Kociemba.

Las tablas de los 6 giros básicos **se derivan del motor geométrico**: se
aplica cada giro a un 3×3 resuelto y se leen las piezas. Así el modelo de
cubitos es coherente por construcción con el motor de movimientos.

Convención "reemplazado por": ``cp[i]`` es la pieza que ocupa la posición
``i``. Producto ``a * b`` = aplicar ``a`` y luego ``b``.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from .cube_geometry import FACE_NAMES


@dataclass(frozen=True)
class CubieCube:
    cp: Tuple[int, ...]
    co: Tuple[int, ...]
    ep: Tuple[int, ...] = tuple(range(12))
    eo: Tuple[int, ...] = (0,) * 12

    def multiply(self, b: "CubieCube") -> "CubieCube":
        cp = tuple(self.cp[b.cp[i]] for i in range(8))
        co = tuple((self.co[b.cp[i]] + b.co[i]) % 3 for i in range(8))
        ep = tuple(self.ep[b.ep[i]] for i in range(12))
        eo = tuple((self.eo[b.ep[i]] + b.eo[i]) % 2 for i in range(12))
        return CubieCube(cp, co, ep, eo)

    def __mul__(self, other: "CubieCube") -> "CubieCube":
        return self.multiply(other)


IDENTITY = CubieCube(tuple(range(8)), (0,) * 8)


@lru_cache(maxsize=1)
def basic_moves() -> Tuple[CubieCube, ...]:
    """Cubitos de los giros horarios U, R, F, D, L, B (derivados del motor)."""
    from .cube_moves import Move, get_engine
    from .cube_pieces import get_piece_model, read_corners, read_midges
    from .cube_state import CubeState

    model = get_piece_model(3)
    scheme = np.arange(6)
    out = []
    for face in FACE_NAMES:
        st = CubeState(3)
        get_engine(3).apply_move(st.data, Move(face))
        flat = st.data.reshape(-1)
        cp, co = read_corners(flat, model, scheme)
        ep, eo = read_midges(flat, model, scheme)
        out.append(CubieCube(tuple(cp), tuple(co), tuple(ep), tuple(eo)))
    return tuple(out)


@lru_cache(maxsize=1)
def all_moves18() -> Tuple[CubieCube, ...]:
    """Los 18 giros de cara: índice ``cara*3 + (cuartos-1)``."""
    out = []
    for m in basic_moves():
        cur = m
        for _ in range(3):
            out.append(cur)
            cur = cur * m
    return tuple(out)


def cache_dir() -> Optional[Path]:
    """Directorio de caché de tablas (``RUBIK_ENGINE_CACHE`` o ``~/.cache``)."""
    env = os.environ.get("RUBIK_ENGINE_CACHE")
    if env == "":
        return None
    path = Path(env) if env else Path.home() / ".cache" / "rubik_engine"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return path


_save_lock = threading.Lock()


def load_tables(name: str) -> Optional[dict]:
    d = cache_dir()
    if d is None:
        return None
    p = d / f"{name}.npz"
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as data:
            return {k: data[k] for k in data.files}
    except Exception:
        return None


def save_tables(name: str, arrays: dict) -> None:
    d = cache_dir()
    if d is None:
        return
    p = d / f"{name}.npz"
    tmp = d / f"{name}.{os.getpid()}.tmp.npz"
    with _save_lock:
        try:
            np.savez(tmp, **arrays)
            os.replace(tmp, p)
        except OSError:
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Utilidades vectorizadas
# ---------------------------------------------------------------------------

def all_permutations(k: int) -> np.ndarray:
    """Todas las permutaciones de 0..k-1 en orden lexicográfico (fila = rango)."""
    import itertools

    return np.array(list(itertools.permutations(range(k))), dtype=np.int8)


def perm_rank(perms: np.ndarray) -> np.ndarray:
    """Rango lexicográfico (código de Lehmer) de cada fila."""
    perms = np.asarray(perms)
    m, k = perms.shape
    rank = np.zeros(m, dtype=np.int64)
    for i in range(k):
        smaller = (perms[:, i + 1:] < perms[:, i:i + 1]).sum(axis=1)
        rank = rank * (k - i) + smaller
    return rank


def bfs_distance(size: int, start: List[int], neighbours, max_depth: int = 60) -> np.ndarray:
    """BFS vectorizado: ``neighbours(frontier) -> lista de arrays de vecinos``."""
    dist = np.full(size, -1, dtype=np.int8)
    frontier = np.asarray(start, dtype=np.int64)
    dist[frontier] = 0
    depth = 0
    while frontier.size and depth < max_depth:
        nxt_parts = []
        for nb in neighbours(frontier):
            nb = nb[dist[nb] < 0]
            if nb.size:
                nb = np.unique(nb)
                dist[nb] = depth + 1
                nxt_parts.append(nb)
        depth += 1
        frontier = np.concatenate(nxt_parts) if nxt_parts else np.empty(0, dtype=np.int64)
    return dist
