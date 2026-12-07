"""Solucionador óptimo de esquinas (cubo 2×2 y etapa de esquinas del N×N).

Con la esquina DBL fija, el grupo de las esquinas bajo ⟨U, R, F⟩ tiene
7!·3⁶ = 3 674 160 estados. Se calcula la distancia exacta de **todos** ellos
con un BFS vectorizado (numpy) y se resuelve descendiendo por la tabla: cada
solución es óptima en métrica HTM (giros de cara, media vuelta = 1).

En un 2×2 no hay centros, de modo que cualquier orientación global vale: se
elige el esquema de colores que deja DBL resuelta y la solución es óptima.
En la etapa de esquinas de un cubo impar (centros fijos) primero se coloca
DBL con una búsqueda exhaustiva corta (≤ 3 giros) y después se usa la tabla.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

from .cube_moves import Move
from .cube_pieces import DBL_, InvalidCubeState, detect_scheme, get_piece_model, read_corners
from .cube_state import CubeState
from .cubie import (
    CubieCube,
    all_moves18,
    all_permutations,
    bfs_distance,
    load_tables,
    perm_rank,
    save_tables,
)
from .resources import CancellationToken
from .solver_interface import SolveContext, SolveResult, Solver, SolverError, StageReport

_POS = [0, 1, 2, 3, 4, 5, 7]  # posiciones (y piezas) distintas de DBL
_LOCAL = {p: i for i, p in enumerate(_POS)}
_FACES = ("U", "R", "F")  # caras que no mueven DBL
_FACE_IDX18 = {"U": 0, "R": 1, "F": 2, "D": 3, "L": 4, "B": 5}
_N_PERM = 5040
_N_TWIST = 729
_TABLE_VERSION = "corners-v1"


def _twist_encode(co: np.ndarray) -> np.ndarray:
    out = np.zeros(co.shape[0], dtype=np.int64)
    for i in range(6):
        out = out * 3 + co[:, i]
    return out


def _twist_decode_all() -> np.ndarray:
    co = np.zeros((_N_TWIST, 7), dtype=np.int64)
    v = np.arange(_N_TWIST)
    for i in range(5, -1, -1):
        co[:, i] = v % 3
        v //= 3
    co[:, 6] = (-co[:, :6].sum(axis=1)) % 3
    return co


class CornerTable:
    """Tabla de distancias exacta del grupo de esquinas con DBL fija."""

    _instance: Optional["CornerTable"] = None
    _lock = threading.Lock()

    def __init__(self):
        moves18 = all_moves18()
        # 9 movimientos: U, U2, U', R, R2, R', F, F2, F'.
        self.move_names: List[Tuple[str, int]] = []
        local_moves = []
        for face in _FACES:
            for t in (1, 2, 3):
                mv = moves18[_FACE_IDX18[face] * 3 + t - 1]
                assert mv.cp[DBL_] == DBL_ and mv.co[DBL_] == 0
                cp = np.array([_LOCAL[mv.cp[p]] for p in _POS])
                co = np.array([mv.co[p] for p in _POS])
                local_moves.append((cp, co))
                self.move_names.append((face, t))
        self._local_moves = local_moves
        cached = load_tables(_TABLE_VERSION)
        if cached is not None and cached.get("dist") is not None and cached["dist"].size == _N_PERM * _N_TWIST:
            self.perm_move = cached["perm_move"]
            self.twist_move = cached["twist_move"]
            self.dist = cached["dist"]
        else:
            self._build()
            save_tables(_TABLE_VERSION, {"perm_move": self.perm_move, "twist_move": self.twist_move,
                                         "dist": self.dist})
        self._dist_bytes = self.dist.tobytes()
        self._pm = self.perm_move.tolist()
        self._tm = self.twist_move.tolist()

    def _build(self) -> None:
        perms = all_permutations(7).astype(np.int64)
        twists = _twist_decode_all()
        self.perm_move = np.zeros((_N_PERM, 9), dtype=np.int32)
        self.twist_move = np.zeros((_N_TWIST, 9), dtype=np.int32)
        for m, (cp, co) in enumerate(self._local_moves):
            self.perm_move[:, m] = perm_rank(perms[:, cp])
            self.twist_move[:, m] = _twist_encode((twists[:, cp] + co) % 3)
        pm, tm = self.perm_move, self.twist_move

        def neighbours(frontier):
            p = frontier // _N_TWIST
            t = frontier % _N_TWIST
            return [pm[p, m].astype(np.int64) * _N_TWIST + tm[t, m] for m in range(9)]

        self.dist = bfs_distance(_N_PERM * _N_TWIST, [0], neighbours)
        if np.any(self.dist < 0):  # pragma: no cover - comprobación de integridad
            raise AssertionError("la tabla de esquinas no cubre todos los estados")

    @classmethod
    def get(cls) -> "CornerTable":
        with cls._lock:
            if cls._instance is None:
                cls._instance = CornerTable()
            return cls._instance

    def encode(self, cp: List[int], co: List[int]) -> int:
        if cp[DBL_] != DBL_ or co[DBL_] != 0:
            raise ValueError("DBL debe estar resuelta")
        lp = np.array([[_LOCAL[cp[p]] for p in _POS]])
        lc = np.array([[co[p] for p in _POS]])
        return int(perm_rank(lp)[0]) * _N_TWIST + int(_twist_encode(lc)[0])

    def distance(self, cp: List[int], co: List[int]) -> int:
        return self._dist_bytes[self.encode(cp, co)]

    def solve(self, cp: List[int], co: List[int], token: Optional[CancellationToken] = None) -> List[Move]:
        state = self.encode(cp, co)
        d = self._dist_bytes[state]
        out: List[Move] = []
        last_face = None
        while d > 0:
            if token is not None:
                token.check()
            p, t = divmod(state, _N_TWIST)
            for m in range(9):
                face, turns = self.move_names[m]
                if face == last_face:
                    continue
                nxt = self._pm[p][m] * _N_TWIST + self._tm[t][m]
                if self._dist_bytes[nxt] == d - 1:
                    out.append(Move(face, 1, 1, turns))
                    state, d, last_face = nxt, d - 1, face
                    break
            else:  # pragma: no cover
                raise SolverError("tabla de esquinas inconsistente")
        return out


def _apply_cubie(cc: CubieCube, move: Move) -> CubieCube:
    return cc * all_moves18()[_FACE_IDX18[move.face] * 3 + move.turns - 1]


def place_dbl(cp: List[int], co: List[int], max_depth: int = 6) -> List[Move]:
    """Giros de cara más cortos que llevan la pieza DBL a su sitio orientada."""
    start = CubieCube(tuple(cp), tuple(co))
    if start.cp[DBL_] == DBL_ and start.co[DBL_] == 0:
        return []
    moves = [Move(f, 1, 1, t) for f in ("D", "L", "B", "U", "R", "F") for t in (1, 2, 3)]

    def key(cc: CubieCube):
        i = cc.cp.index(DBL_)
        return i, cc.co[i]

    seen = {key(start)}
    queue = deque([(start, [])])
    while queue:
        cc, path = queue.popleft()
        for mv in moves:
            if path and path[-1].face == mv.face:
                continue
            nxt = _apply_cubie(cc, mv)
            k = key(nxt)
            if k in seen:
                continue
            npath = path + [mv]
            if nxt.cp[DBL_] == DBL_ and nxt.co[DBL_] == 0:
                return npath
            seen.add(k)
            if len(npath) < max_depth:
                queue.append((nxt, npath))
    raise SolverError("no se pudo colocar la esquina DBL")  # pragma: no cover


def solve_corners(state: CubeState, scheme: Optional[np.ndarray] = None,
                  token: Optional[CancellationToken] = None) -> List[Move]:
    """Movimientos de caras exteriores que resuelven las 8 esquinas de ``state``."""
    model = get_piece_model(state.n)
    flat = state.data.reshape(-1)
    if scheme is None:
        scheme = detect_scheme(flat, model)
    cp, co = read_corners(flat, model, scheme)
    if sorted(cp) != list(range(8)) or sum(co) % 3:
        raise InvalidCubeState("esquinas imposibles (piezas repetidas o una esquina girada)")
    pre = place_dbl(cp, co)
    if pre:
        cc = CubieCube(tuple(cp), tuple(co))
        for mv in pre:
            cc = _apply_cubie(cc, mv)
        cp, co = list(cc.cp), list(cc.co)
    return pre + CornerTable.get().solve(cp, co, token)


class Optimal2x2Solver(Solver):
    name = "optimal-2x2"
    description = "Tabla completa de distancias del 2x2 (3 674 160 estados); soluciones óptimas en HTM."
    min_n = 2
    max_n = 2
    optimal = True
    limitations = ("Solo 2x2. Óptimo en métrica HTM usando giros U, R, F (cualquier solución del 2x2 "
                   "se puede expresar así fijando una esquina). La tabla (~3,5 MB) se calcula la "
                   "primera vez (~1-3 s) y se guarda en caché.")

    def estimate(self, n: int) -> dict:
        return {"max_moves": 11, "table_bytes": _N_PERM * _N_TWIST}

    def solve(self, state: CubeState, context: SolveContext) -> SolveResult:
        t0 = time.perf_counter()
        context.report("esquinas", 0.0)
        moves = solve_corners(state, token=context.token)
        context.report("esquinas", 1.0)
        dt = time.perf_counter() - t0
        return SolveResult(self.name, state.n, moves, dt,
                           [StageReport("esquinas (óptimo)", len(moves), dt)],
                           {"optimal_htm": True})
