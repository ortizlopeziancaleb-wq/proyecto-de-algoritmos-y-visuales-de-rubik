"""Solucionador 3×3 en dos fases (algoritmo de Kociemba).

Fase 1: llevar el cubo al subgrupo G1 = ⟨U, D, R2, L2, F2, B2⟩ (orientación
de esquinas y aristas correcta y aristas del ecuador en el ecuador).
Fase 2: resolver dentro de G1 con esos 10 movimientos.

* Tablas de movimiento sobre coordenadas, construidas de forma vectorizada
  con numpy a partir del modelo de cubitos (derivado del motor geométrico).
* Tablas de poda (distancias exactas de proyecciones) por BFS vectorizado.
* Búsqueda IDA* en ambas fases. Tras la primera solución se sigue buscando
  soluciones más cortas hasta agotar el presupuesto de tiempo.

Limitaciones: no garantiza la solución óptima (típicamente 19–23 giros HTM
con el presupuesto por defecto). La primera ejecución construye las tablas
(~2–5 s) y las guarda en caché.
"""

from __future__ import annotations

import itertools
import threading
import time
from typing import List, Optional

import numpy as np

from .cube_moves import Move, simplify_moves
from .cube_pieces import (
    InvalidCubeState,
    detect_scheme,
    get_piece_model,
    permutation_parity,
    read_corners,
    read_midges,
)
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

_FACES = "URFDLB"
N_TWIST, N_FLIP, N_SLICE = 2187, 2048, 495
N_PERM8, N_PERM4 = 40320, 24
P2_MOVES = (0, 1, 2, 4, 7, 9, 10, 11, 13, 16)  # U U2 U' R2 F2 D D2 D' L2 B2
_TABLE_VERSION = "kociemba-v1"


def _encode_base(arr: np.ndarray, base: int, k: int) -> np.ndarray:
    out = np.zeros(arr.shape[0], dtype=np.int64)
    for i in range(k):
        out = out * base + arr[:, i]
    return out


def _decode_orient(count: int, base: int, k: int, total: int) -> np.ndarray:
    arr = np.zeros((count, total), dtype=np.int64)
    v = np.arange(count)
    for i in range(k - 1, -1, -1):
        arr[:, i] = v % base
        v //= base
    arr[:, total - 1] = (-arr[:, :k].sum(axis=1)) % base
    return arr


class KociembaTables:
    _instance: Optional["KociembaTables"] = None
    _lock = threading.Lock()

    def __init__(self):
        moves = all_moves18()
        self.mcp = np.array([m.cp for m in moves])
        self.mco = np.array([m.co for m in moves])
        self.mep = np.array([m.ep for m in moves])
        self.meo = np.array([m.eo for m in moves])
        combos = list(itertools.combinations(range(12), 4))
        self.slice_lut = np.full(4096, -1, dtype=np.int64)
        self.slice_occ = np.zeros((N_SLICE, 12), dtype=bool)
        for i, c in enumerate(combos):
            self.slice_lut[sum(1 << p for p in c)] = i
            self.slice_occ[i, list(c)] = True
        self.slice_solved = int(self.slice_lut[sum(1 << p for p in (8, 9, 10, 11))])
        cached = load_tables(_TABLE_VERSION)
        names = ("twist_move", "flip_move", "slice_move", "corner_move", "ud_move", "sp_move",
                 "pt_ts", "pt_fs", "pt_cs", "pt_es")
        if cached is not None and all(k in cached for k in names):
            for k in names:
                setattr(self, k, cached[k])
        else:
            self._build()
            save_tables(_TABLE_VERSION, {k: getattr(self, k) for k in names})
        # Versiones en listas/bytes: el acceso escalar es mucho más rápido.
        self.tm = self.twist_move.tolist()
        self.fm = self.flip_move.tolist()
        self.sm = self.slice_move.tolist()
        self.cm = self.corner_move.tolist()
        self.um = self.ud_move.tolist()
        self.spm = self.sp_move.tolist()
        self.b_ts = self.pt_ts.tobytes()
        self.b_fs = self.pt_fs.tobytes()
        self.b_cs = self.pt_cs.tobytes()
        self.b_es = self.pt_es.tobytes()

    @classmethod
    def get(cls) -> "KociembaTables":
        with cls._lock:
            if cls._instance is None:
                cls._instance = KociembaTables()
            return cls._instance

    def _build(self) -> None:
        mcp, mco, mep, meo = self.mcp, self.mco, self.mep, self.meo
        co_all = _decode_orient(N_TWIST, 3, 7, 8)
        eo_all = _decode_orient(N_FLIP, 2, 11, 12)
        self.twist_move = np.zeros((N_TWIST, 18), dtype=np.int16)
        self.flip_move = np.zeros((N_FLIP, 18), dtype=np.int16)
        self.slice_move = np.zeros((N_SLICE, 18), dtype=np.int16)
        weights = 1 << np.arange(12)
        for m in range(18):
            self.twist_move[:, m] = _encode_base((co_all[:, mcp[m]] + mco[m]) % 3, 3, 7)
            self.flip_move[:, m] = _encode_base((eo_all[:, mep[m]] + meo[m]) % 2, 2, 11)
            occ = self.slice_occ[:, mep[m]]
            self.slice_move[:, m] = self.slice_lut[(occ * weights).sum(axis=1)]
        p8 = all_permutations(8).astype(np.int64)
        p4 = all_permutations(4).astype(np.int64)
        self.corner_move = np.zeros((N_PERM8, 10), dtype=np.int32)
        self.ud_move = np.zeros((N_PERM8, 10), dtype=np.int32)
        self.sp_move = np.zeros((N_PERM4, 10), dtype=np.int32)
        for j, m in enumerate(P2_MOVES):
            self.corner_move[:, j] = perm_rank(p8[:, mcp[m]])
            if np.any(mep[m][:8] >= 8):  # pragma: no cover
                raise AssertionError("un movimiento de fase 2 saca aristas U/D de su capa")
            self.ud_move[:, j] = perm_rank(p8[:, mep[m][:8]])
            self.sp_move[:, j] = perm_rank(p4[:, mep[m][8:] - 8])

        tw, fl, sl = self.twist_move, self.flip_move, self.slice_move

        def nb_ts(fr):
            t, s = fr // N_SLICE, fr % N_SLICE
            return [tw[t, m].astype(np.int64) * N_SLICE + sl[s, m] for m in range(18)]

        def nb_fs(fr):
            f, s = fr // N_SLICE, fr % N_SLICE
            return [fl[f, m].astype(np.int64) * N_SLICE + sl[s, m] for m in range(18)]

        cm, um, spm = self.corner_move, self.ud_move, self.sp_move

        def nb_cs(fr):
            c, p = fr // N_PERM4, fr % N_PERM4
            return [cm[c, j].astype(np.int64) * N_PERM4 + spm[p, j] for j in range(10)]

        def nb_es(fr):
            e, p = fr // N_PERM4, fr % N_PERM4
            return [um[e, j].astype(np.int64) * N_PERM4 + spm[p, j] for j in range(10)]

        s0 = self.slice_solved
        self.pt_ts = bfs_distance(N_TWIST * N_SLICE, [s0], nb_ts)
        self.pt_fs = bfs_distance(N_FLIP * N_SLICE, [s0], nb_fs)
        self.pt_cs = bfs_distance(N_PERM8 * N_PERM4, [0], nb_cs)
        self.pt_es = bfs_distance(N_PERM8 * N_PERM4, [0], nb_es)
        for name in ("pt_ts", "pt_fs", "pt_cs", "pt_es"):
            if np.any(getattr(self, name) < 0):  # pragma: no cover
                raise AssertionError(f"tabla de poda {name} incompleta")

    # ------------------------------------------------------------ coordenadas
    def twist(self, cc: CubieCube) -> int:
        v = 0
        for i in range(7):
            v = v * 3 + cc.co[i]
        return v

    def flip(self, cc: CubieCube) -> int:
        v = 0
        for i in range(11):
            v = v * 2 + cc.eo[i]
        return v

    def slice(self, cc: CubieCube) -> int:
        mask = sum(1 << i for i in range(12) if cc.ep[i] >= 8)
        return int(self.slice_lut[mask])


def _rank(seq) -> int:
    return int(perm_rank(np.array([seq]))[0])


class _Search:
    def __init__(self, tables: KociembaTables, cc: CubieCube, token: CancellationToken,
                 improve_time: float, target_length: int, max_length: int):
        self.t = tables
        self.cc = cc
        self.token = token
        self.improve_time = improve_time
        self.target = target_length
        self.max_length = max_length
        self.best: Optional[List[int]] = None
        self.best_time: Optional[float] = None
        self.t0 = time.perf_counter()
        self.nodes = 0
        self.stop = False
        self.p1_path: List[int] = []
        self.p2_path: List[int] = []
        self.moves18 = all_moves18()

    def _tick(self) -> None:
        self.nodes += 1
        if (self.nodes & 0x3FFF) == 0:
            self.token.check()
            if self.best is not None and time.perf_counter() - self.best_time > self.improve_time:
                self.stop = True

    def run(self) -> List[int]:
        t = self.t
        tw, fl, sl = t.twist(self.cc), t.flip(self.cc), t.slice(self.cc)
        for d1 in range(0, 21):
            if self.best is not None and d1 >= len(self.best):
                break
            self._p1(tw, fl, sl, d1, -1)
            if self.stop:
                break
        if self.best is None:
            raise SolverError("Kociemba: no se encontró solución")
        return self.best

    def _p1(self, tw: int, fl: int, sl: int, togo: int, last: int) -> None:
        t = self.t
        self._tick()
        if togo == 0:
            if tw == 0 and fl == 0 and sl == t.slice_solved:
                if self.p1_path and self.p1_path[-1] in P2_MOVES:
                    return
                self._phase2()
            return
        h = max(t.b_ts[tw * N_SLICE + sl], t.b_fs[fl * N_SLICE + sl])
        if h > togo:
            return
        tm, fm, sm = t.tm[tw], t.fm[fl], t.sm[sl]
        for m in range(18):
            face = m // 3
            if face == last or face == last - 3:
                continue
            self.p1_path.append(m)
            self._p1(tm[m], fm[m], sm[m], togo - 1, face)
            self.p1_path.pop()
            if self.stop:
                return

    def _phase2(self) -> None:
        cc = self.cc
        for m in self.p1_path:
            cc = cc * self.moves18[m]
        if any(e >= 8 for e in cc.ep[:8]):  # pragma: no cover
            raise AssertionError("estado fuera de G1 tras la fase 1")
        c = _rank(cc.cp)
        e = _rank(cc.ep[:8])
        sp = _rank([x - 8 for x in cc.ep[8:]])
        d1 = len(self.p1_path)
        bound = (len(self.best) - 1 - d1) if self.best is not None else (self.max_length - d1)
        if bound < 0:
            return
        t = self.t
        h = max(t.b_cs[c * N_PERM4 + sp], t.b_es[e * N_PERM4 + sp])
        last = self.p1_path[-1] // 3 if self.p1_path else -1
        for d2 in range(h, bound + 1):
            self.p2_path = []
            if self._p2(c, e, sp, d2, last):
                self.best = list(self.p1_path) + list(self.p2_path)
                self.best_time = time.perf_counter()
                if len(self.best) <= self.target:
                    self.stop = True
                return
            if self.stop:
                return

    def _p2(self, c: int, e: int, sp: int, togo: int, last: int) -> bool:
        if togo == 0:
            return c == 0 and e == 0 and sp == 0
        t = self.t
        self._tick()
        if max(t.b_cs[c * N_PERM4 + sp], t.b_es[e * N_PERM4 + sp]) > togo:
            return False
        cm, um, spm = t.cm[c], t.um[e], t.spm[sp]
        for j, m in enumerate(P2_MOVES):
            face = m // 3
            if face == last or face == last - 3:
                continue
            self.p2_path.append(m)
            if self._p2(cm[j], um[j], spm[j], togo - 1, face):
                return True
            self.p2_path.pop()
            if self.stop:
                return False
        return False


def cubie_from_state(state: CubeState) -> CubieCube:
    """Convierte un 3×3 a cubitos, validando que sea resoluble."""
    if state.n != 3:
        raise ValueError("se requiere un cubo 3x3")
    model = get_piece_model(3)
    flat = state.data.reshape(-1)
    scheme = detect_scheme(flat, model)
    cp, co = read_corners(flat, model, scheme)
    ep, eo = read_midges(flat, model, scheme)
    if sorted(cp) != list(range(8)) or sorted(ep) != list(range(12)):
        raise InvalidCubeState("piezas repetidas o ausentes")
    if sum(co) % 3:
        raise InvalidCubeState("una esquina está girada")
    if sum(eo) % 2:
        raise InvalidCubeState("una arista está volteada")
    if permutation_parity(cp) != permutation_parity(ep):
        raise InvalidCubeState("paridad imposible (dos piezas intercambiadas)")
    return CubieCube(tuple(cp), tuple(co), tuple(ep), tuple(eo))


class KociembaSolver(Solver):
    name = "kociemba"
    description = "Algoritmo de dos fases de Kociemba para el 3x3 (IDA* con tablas de poda)."
    min_n = 3
    max_n = 3
    optimal = False
    limitations = ("Solo 3x3. Casi óptimo, no óptimo garantizado (habitualmente 19-23 giros HTM). "
                   "Tras la primera solución busca otras más cortas durante 'improve_time' segundos "
                   "(1,0 por defecto) o hasta llegar a 'target_length' (20). Primera ejecución: "
                   "construcción de tablas (~25 MB, unos segundos) con caché en disco.")

    def estimate(self, n: int) -> dict:
        return {"typical_moves": "19-23", "table_bytes": 25_000_000}

    def solve(self, state: CubeState, context: SolveContext) -> SolveResult:
        t0 = time.perf_counter()
        cc = cubie_from_state(state)
        context.report("tablas", 0.0)
        tables = KociembaTables.get()
        t_tables = time.perf_counter() - t0
        context.report("búsqueda", 0.1)
        opts = context.options
        search = _Search(tables, cc, context.token,
                         improve_time=float(opts.get("improve_time", 1.0)),
                         target_length=int(opts.get("target_length", 20)),
                         max_length=int(opts.get("max_length", 30)))
        idx = search.run()
        moves = simplify_moves([Move(_FACES[m // 3], 1, 1, m % 3 + 1) for m in idx], 3)
        context.report("búsqueda", 1.0)
        dt = time.perf_counter() - t0
        return SolveResult(self.name, 3, moves, dt,
                           [StageReport("tablas", 0, t_tables),
                            StageReport("dos fases (IDA*)", len(moves), dt - t_tables,
                                        f"nodos={search.nodes}")],
                           {"nodes": search.nodes})
