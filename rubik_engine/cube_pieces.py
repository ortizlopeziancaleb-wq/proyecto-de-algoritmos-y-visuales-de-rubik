"""Modelo de piezas: esquinas, aristas (centrales y "wings") y centros.

Las ranuras ("slots") son tuplas ordenadas de índices planos de pegatinas.
Se obtienen de la geometría, de modo que valen para cualquier N ≥ 2.

* Esquinas: 8 ranuras de 3 pegatinas, orden y orientación de Kociemba
  (URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB; primera pegatina en U/D).
* Aristas centrales (N impar): 12 ranuras de 2 pegatinas con el orden de
  Kociemba (UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR).
* Wings: para cada k en 1..⌊(N-2)/2⌋ una órbita de 24 ranuras. Como una wing
  no puede voltearse en su sitio, el orden de las pegatinas de cada ranura se
  propaga mediante movimientos desde una ranura de referencia; así cada pieza
  queda identificada de forma única por los colores leídos en orden.
* Centros: órbitas de 24 pegatinas (y 6 centros fijos si N es impar).
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cube_geometry import (
    D,
    F,
    L,
    R,
    B,
    U,
    image_of,
    sticker_coords,
    sticker_index,
)
from .resources import EngineError

CORNER_NAMES = ("URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB")
EDGE_NAMES = ("UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR")
URF_, UFL_, ULB_, UBR_, DFR_, DLF_, DBL_, DRB_ = range(8)

# Facelets de Kociemba en coordenadas de 3x3 (cara, fila, columna).
CORNER_FACELETS = (
    ((U, 2, 2), (R, 0, 0), (F, 0, 2)),
    ((U, 2, 0), (F, 0, 0), (L, 0, 2)),
    ((U, 0, 0), (L, 0, 0), (B, 0, 2)),
    ((U, 0, 2), (B, 0, 0), (R, 0, 2)),
    ((D, 0, 2), (F, 2, 2), (R, 2, 0)),
    ((D, 0, 0), (L, 2, 2), (F, 2, 0)),
    ((D, 2, 0), (B, 2, 2), (L, 2, 0)),
    ((D, 2, 2), (R, 2, 2), (B, 2, 0)),
)
EDGE_FACELETS = (
    ((U, 1, 2), (R, 0, 1)),
    ((U, 2, 1), (F, 0, 1)),
    ((U, 1, 0), (L, 0, 1)),
    ((U, 0, 1), (B, 0, 1)),
    ((D, 1, 2), (R, 2, 1)),
    ((D, 0, 1), (F, 2, 1)),
    ((D, 1, 0), (L, 2, 1)),
    ((D, 2, 1), (B, 2, 1)),
    ((F, 1, 2), (R, 1, 0)),
    ((F, 1, 0), (L, 1, 2)),
    ((B, 1, 2), (L, 1, 0)),
    ((B, 1, 0), (R, 1, 2)),
)


class InvalidCubeState(EngineError, ValueError):
    """El estado no corresponde a un cubo físicamente alcanzable."""


def _scale(coord: int, n: int, i: int) -> int:
    return 0 if coord == 0 else (n - 1 if coord == 2 else i)


def _partner(n: int, s1: int, face2: int) -> int:
    """Pegatina del mismo cubito que ``s1`` situada en ``face2``."""
    from .cube_geometry import NORMALS

    _, pos, _ = sticker_coords(n, np.array([s1]))
    return int(sticker_index(n, pos, NORMALS[[face2]])[0])


def corner_slot(n: int, i: int) -> Tuple[int, int, int]:
    out = []
    for face, r, c in CORNER_FACELETS[i]:
        out.append(face * n * n + _scale(r, n, 0) * n + _scale(c, n, 0))
    return tuple(out)  # type: ignore[return-value]


def edge_slot(n: int, e: int, i: int) -> Tuple[int, int]:
    """Ranura de arista ``e`` en el índice ``i`` (1..N-2) de la primera pegatina."""
    (f1, r1, c1), (f2, _, _) = EDGE_FACELETS[e]
    s1 = f1 * n * n + _scale(r1, n, i) * n + _scale(c1, n, i)
    return (s1, _partner(n, s1, f2))


@dataclass(frozen=True)
class WingOrbit:
    k: int  # índices k y N-1-k
    slots: Tuple[Tuple[int, int], ...]


@dataclass(frozen=True)
class CenterOrbit:
    rep: Tuple[int, int]  # representante (fila, columna) en la cara
    kind: str  # 'x', 't' u 'oblique'
    slots: Tuple[int, ...]  # 24 índices planos


def center_rotations(n: int, i: int, j: int) -> List[Tuple[int, int]]:
    out = []
    r, c = i, j
    for _ in range(4):
        if (r, c) not in out:
            out.append((r, c))
        r, c = c, n - 1 - r
    return out


class PieceModel:
    """Ranuras y órbitas de un cubo de lado ``n`` (n ≥ 2)."""

    def __init__(self, n: int):
        if n < 2:
            raise ValueError("el modelo de piezas requiere N >= 2")
        self.n = n
        self.corner_slots: List[Tuple[int, int, int]] = [corner_slot(n, i) for i in range(8)]
        self.midge_slots: Optional[List[Tuple[int, int]]] = None
        self.fixed_centers: Optional[List[int]] = None
        if n % 2 == 1:
            mid = n // 2
            self.midge_slots = [edge_slot(n, e, mid) for e in range(12)]
            self.fixed_centers = [f * n * n + mid * n + mid for f in range(6)]
        self.wing_orbits: List[WingOrbit] = [self._build_wing_orbit(k) for k in range(1, (n - 2) // 2 + 1)]
        self.center_orbits: List[CenterOrbit] = self._build_center_orbits()

    # ------------------------------------------------------------------ wings
    def _build_wing_orbit(self, k: int) -> WingOrbit:
        n = self.n
        start = edge_slot(n, 0, k)
        gens = []
        for axis in range(3):
            for layer in sorted({0, n - 1, k, n - 1 - k}):
                gens.append((axis, layer))
        seen: Dict[frozenset, Tuple[int, int]] = {frozenset(start): start}
        order = [start]
        queue = deque([start])
        while queue:
            slot = queue.popleft()
            arr = np.array(slot, dtype=np.int64)
            for axis, layer in gens:
                img = tuple(int(v) for v in image_of(n, arr, axis, (layer,), 1))
                key = frozenset(img)
                prev = seen.get(key)
                if prev is None:
                    seen[key] = img  # type: ignore[assignment]
                    order.append(img)  # type: ignore[arg-type]
                    queue.append(img)  # type: ignore[arg-type]
                elif prev != img:
                    raise AssertionError("inconsistencia de orientación en una órbita de wings")
        if len(order) != 24:
            raise AssertionError(f"órbita de wings k={k} con {len(order)} ranuras")
        return WingOrbit(k, tuple(order))  # type: ignore[arg-type]

    # ---------------------------------------------------------------- centros
    def _build_center_orbits(self) -> List[CenterOrbit]:
        n = self.n
        reps = []
        seen = set()
        for i in range(1, n - 1):
            for j in range(1, n - 1):
                if n % 2 == 1 and i == j == n // 2:
                    continue
                rot = center_rotations(n, i, j)
                key = min(rot)
                if key in seen:
                    continue
                seen.add(key)
                reps.append(key)
        orbits = []
        nn = n * n
        for (i, j) in reps:
            rot = center_rotations(n, i, j)
            if i == j or i + j == n - 1:
                kind = "x"
            elif n % 2 == 1 and (i == n // 2 or j == n // 2):
                kind = "t"
            else:
                kind = "oblique"
            slots = tuple(f * nn + r * n + c for f in range(6) for (r, c) in rot)
            orbits.append(CenterOrbit((i, j), kind, slots))
        return orbits

    # --------------------------------------------------------------- consultas
    def face_of(self, sticker: int) -> int:
        return sticker // (self.n * self.n)


_MODELS: Dict[int, PieceModel] = {}
_MODELS_LOCK = threading.Lock()


def get_piece_model(n: int) -> PieceModel:
    with _MODELS_LOCK:
        m = _MODELS.get(n)
        if m is None:
            m = PieceModel(n)
            if len(_MODELS) > 16:
                _MODELS.clear()
            _MODELS[n] = m
        return m


# ---------------------------------------------------------------------------
# Esquema de colores e identificación de piezas
# ---------------------------------------------------------------------------

def opposite_colors_from_corners(flat: np.ndarray, model: PieceModel) -> List[int]:
    """Deduce los pares de colores opuestos (nunca comparten esquina)."""
    adj = np.zeros((6, 6), dtype=bool)
    for slot in model.corner_slots:
        cols = [int(flat[s]) for s in slot]
        if len(set(cols)) != 3:
            raise InvalidCubeState(f"una esquina tiene colores repetidos: {cols}")
        for a in cols:
            for b in cols:
                if a != b:
                    adj[a, b] = True
    opp = [-1] * 6
    for c in range(6):
        cands = [d for d in range(6) if d != c and not adj[c, d]]
        if len(cands) != 1:
            raise InvalidCubeState("no se pueden deducir los colores opuestos a partir de las esquinas")
        opp[c] = cands[0]
    for c in range(6):
        if opp[opp[c]] != c:
            raise InvalidCubeState("los pares de colores opuestos son incoherentes")
    return opp


def detect_scheme(flat: np.ndarray, model: PieceModel) -> np.ndarray:
    """Color que debe tener cada cara en el estado resuelto.

    N impar: lo fijan los centros fijos. N par: se elige de modo que la
    esquina situada en DBL ya esté en su sitio (las 24 orientaciones globales
    son equivalentes en un cubo sin centros fijos).
    """
    if model.fixed_centers is not None:
        scheme = np.array([int(flat[s]) for s in model.fixed_centers], dtype=np.int64)
        if len(set(scheme.tolist())) != 6:
            raise InvalidCubeState("los centros fijos no tienen seis colores distintos")
        return scheme
    opp = opposite_colors_from_corners(flat, model)
    d_, b_, l_ = (int(flat[s]) for s in model.corner_slots[DBL_])
    scheme = np.empty(6, dtype=np.int64)
    scheme[D], scheme[B], scheme[L] = d_, b_, l_
    scheme[U], scheme[F], scheme[R] = opp[d_], opp[b_], opp[l_]
    if len(set(scheme.tolist())) != 6:
        raise InvalidCubeState("esquema de colores incoherente")
    return scheme


def _solved_colors(scheme: np.ndarray, n: int, slot: Sequence[int]) -> Tuple[int, ...]:
    nn = n * n
    return tuple(int(scheme[s // nn]) for s in slot)


def read_corners(flat: np.ndarray, model: PieceModel, scheme: np.ndarray) -> Tuple[List[int], List[int]]:
    """(cp, co) al estilo Kociemba: ``cp[i]`` = pieza en la posición ``i``."""
    n = model.n
    homes = {_solved_colors(scheme, n, model.corner_slots[j]): j for j in range(8)}
    ud = (int(scheme[U]), int(scheme[D]))
    cp, co = [], []
    for slot in model.corner_slots:
        cols = [int(flat[s]) for s in slot]
        for ori in range(3):
            if cols[ori] in ud:
                break
        else:
            raise InvalidCubeState(f"esquina sin color de U/D: {cols}")
        key = (cols[ori], cols[(ori + 1) % 3], cols[(ori + 2) % 3])
        j = homes.get(key)
        if j is None:
            raise InvalidCubeState(f"esquina imposible: colores {cols}")
        cp.append(j)
        co.append(ori)
    return cp, co


def read_midges(flat: np.ndarray, model: PieceModel, scheme: np.ndarray) -> Tuple[List[int], List[int]]:
    """(ep, eo) de las aristas centrales (N impar) al estilo Kociemba."""
    if model.midge_slots is None:
        raise ValueError("solo los cubos impares tienen aristas centrales")
    n = model.n
    homes = {_solved_colors(scheme, n, model.midge_slots[j]): j for j in range(12)}
    ep, eo = [], []
    for slot in model.midge_slots:
        c0, c1 = int(flat[slot[0]]), int(flat[slot[1]])
        if (c0, c1) in homes:
            ep.append(homes[(c0, c1)])
            eo.append(0)
        elif (c1, c0) in homes:
            ep.append(homes[(c1, c0)])
            eo.append(1)
        else:
            raise InvalidCubeState(f"arista imposible: colores {(c0, c1)}")
    return ep, eo


def read_wing_orbit(flat: np.ndarray, model: PieceModel, scheme: np.ndarray, orbit: WingOrbit) -> List[int]:
    """Para cada ranura de la órbita, índice de la ranura de origen de su pieza."""
    n = model.n
    homes = {_solved_colors(scheme, n, s): j for j, s in enumerate(orbit.slots)}
    out = []
    for slot in orbit.slots:
        key = (int(flat[slot[0]]), int(flat[slot[1]]))
        j = homes.get(key)
        if j is None:
            raise InvalidCubeState(f"wing imposible en la órbita k={orbit.k}: colores {key}")
        out.append(j)
    return out


def permutation_parity(perm: Sequence[int]) -> int:
    """0 si la permutación es par, 1 si es impar."""
    n = len(perm)
    seen = [False] * n
    parity = 0
    for i in range(n):
        if not seen[i]:
            j = i
            length = 0
            while not seen[j]:
                seen[j] = True
                j = perm[j]
                length += 1
            parity ^= (length - 1) & 1
    return parity


def is_permutation(perm: Sequence[int]) -> bool:
    return sorted(perm) == list(range(len(perm)))
