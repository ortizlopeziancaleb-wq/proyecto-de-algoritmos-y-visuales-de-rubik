"""Resolución de órbitas de piezas mediante 3-ciclos puros (conmutadores).

Fundamento
----------
Si los soportes de dos secuencias X e Y comparten exactamente una pieza, el
conmutador ``[X, Y] = X Y X⁻¹ Y⁻¹`` es un 3-ciclo de piezas que no altera
nada más. Conjugarlo con una preparación S (``S C S⁻¹``) da otro 3-ciclo
puro sobre las ranuras ``σ_S⁻¹(a), σ_S⁻¹(b), σ_S⁻¹(c)``.

Este módulo:

1. **Mide** el ciclo base sobre el modelo geométrico y comprueba que es puro
   (solo se mueven las pegatinas de tres piezas de la órbita).
2. Busca por BFS (vectorizado) preparaciones para todos los tríos ordenados
   de ranuras alcanzables → tabla de operadores.
3. Resuelve la órbita con el método de *buffer* (como en la resolución a
   ciegas): en cada paso la pieza del buffer va a su destino.

Las ranuras pueden ser orientadas (aristas centrales: cada posición tiene dos
ranuras, una por orientación) o no (centros y wings).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .cube_geometry import slice_stickers
from .cube_moves import Move, MoveEngine, invert_moves
from .resources import CancellationToken
from .solver_interface import SolverError


class SlotUniverse:
    """Conjunto de ranuras (tuplas de pegatinas) de una órbita."""

    def __init__(self, slots: Sequence[Tuple[int, ...]]):
        self.slots: List[Tuple[int, ...]] = [tuple(int(v) for v in s) for s in slots]
        self.index: Dict[Tuple[int, ...], int] = {s: i for i, s in enumerate(self.slots)}
        if len(self.index) != len(self.slots):
            raise ValueError("ranuras duplicadas")
        pos_ids: Dict[frozenset, int] = {}
        self.position = np.empty(len(self.slots), dtype=np.int64)
        self.ref: List[int] = []
        for i, s in enumerate(self.slots):
            key = frozenset(s)
            if key not in pos_ids:
                pos_ids[key] = len(pos_ids)
                self.ref.append(i)
            self.position[i] = pos_ids[key]
        self.num_positions = len(pos_ids)
        self.flip: Optional[np.ndarray] = None
        if len(self.slots[0]) == 2 and len(self.slots) == 2 * self.num_positions:
            self.flip = np.array([self.index[(s[1], s[0])] for s in self.slots], dtype=np.int64)
        self.stickers = np.array(self.slots, dtype=np.int64)
        self.size = len(self.slots)

    def image(self, engine: MoveEngine, moves: Sequence[Move]) -> np.ndarray:
        """Permutación de ranuras inducida por una secuencia (ranura → ranura)."""
        img = engine.sequence_image(self.stickers.reshape(-1), moves).reshape(self.stickers.shape)
        try:
            return np.array([self.index[tuple(int(v) for v in row)] for row in img], dtype=np.int64)
        except KeyError:
            raise SolverError("una secuencia saca piezas de la órbita o las orienta de forma imposible") from None

    def slot_of(self, position: int, orientation: int = 0) -> int:
        s = self.ref[position]
        if orientation and self.flip is not None:
            s = int(self.flip[s])
        return s


def measure_pure_cycle(engine: MoveEngine, universe: SlotUniverse,
                       seq: Sequence[Move]) -> Optional[Tuple[int, int, int]]:
    """Si ``seq`` es un 3-ciclo puro de piezas de la órbita devuelve las ranuras
    orientadas (a, b, c) con a→b→c→a; si no, ``None``.

    La pureza se comprueba sobre la unión de todas las pegatinas que mueve
    cualquier giro de la secuencia: fuera de las 3 piezas nada puede cambiar.
    """
    n = engine.n
    support = []
    for mv in seq:
        axis, layers, q = mv.axis_layers(n)
        for layer in layers:
            # Soporte completo de la capa (incluida la cara exterior, si la hay).
            support.append(slice_stickers(n, axis, layer))
    union = np.unique(np.concatenate(support))
    img = engine.sequence_image(union, seq)
    moved = set(union[img != union].tolist())
    per_piece = len(universe.slots[0])
    if len(moved) != 3 * per_piece:
        return None
    perm = universe.image(engine, seq)
    moved_pos = sorted({int(universe.position[s]) for s in range(universe.size) if perm[s] != s})
    if len(moved_pos) != 3:
        return None
    stickers_in_orbit = set()
    for p in moved_pos:
        stickers_in_orbit.update(universe.slots[universe.ref[p]])
    if stickers_in_orbit != moved:
        return None
    a = universe.ref[moved_pos[0]]
    b = int(perm[a])
    c = int(perm[b])
    if int(perm[c]) != a:
        return None
    return a, b, c


class CycleOperatorTable:
    """Tabla de 3-ciclos (con preparación) para todos los tríos alcanzables."""

    def __init__(self, engine: MoveEngine, universe: SlotUniverse, base: Sequence[Move],
                 base_cycle: Tuple[int, int, int], setup_moves: Sequence[Move]):
        self.engine = engine
        self.u = universe
        self.base = list(base)
        self.base_inv = invert_moves(self.base)
        self.setup_moves = list(setup_moves)
        k = universe.size
        self.k = k
        perms = np.stack([universe.image(engine, [m]) for m in self.setup_moves]) if self.setup_moves \
            else np.zeros((0, k), dtype=np.int64)
        a, b, c = base_cycle
        sources = [(0, (a, b, c)), (0, (b, c, a)), (0, (c, a, b)),
                   (1, (c, b, a)), (1, (b, a, c)), (1, (a, c, b))]
        if universe.flip is not None:
            fl = universe.flip
            sources += [(kind, (int(fl[x]), int(fl[y]), int(fl[z]))) for kind, (x, y, z) in sources]
        size = k ** 3
        self.parent = np.full(size, -1, dtype=np.int64)
        self.pmove = np.full(size, -1, dtype=np.int32)
        self.kind = np.full(size, -1, dtype=np.int8)
        frontier = []
        for kind, (x, y, z) in sources:
            e = (x * k + y) * k + z
            if self.parent[e] == -1:
                self.parent[e] = -2
                self.kind[e] = kind
                frontier.append(e)
        frontier = np.array(frontier, dtype=np.int64)
        kk = k * k
        while frontier.size:
            x = frontier // kk
            y = (frontier // k) % k
            z = frontier % k
            new_parts = []
            for mi in range(perms.shape[0]):
                p = perms[mi]
                nxt = (p[x] * k + p[y]) * k + p[z]
                mask = self.parent[nxt] == -1
                if not mask.any():
                    continue
                cand = nxt[mask]
                par = frontier[mask]
                cand, first = np.unique(cand, return_index=True)
                par = par[first]
                self.parent[cand] = par
                self.pmove[cand] = mi
                self.kind[cand] = self.kind[par]
                new_parts.append(cand)
            frontier = np.concatenate(new_parts) if new_parts else np.empty(0, dtype=np.int64)
        self.reachable = int((self.parent != -1).sum())

    def _sequence(self, e: int) -> List[Move]:
        path = []
        while self.parent[e] >= 0:
            path.append(self.setup_moves[int(self.pmove[e])])
            e = int(self.parent[e])
        path.reverse()  # T: de la fuente al estado
        kind = int(self.kind[e])
        core = self.base if kind == 0 else self.base_inv
        return invert_moves(path) + core + path

    def lookup(self, x: int, y: int, z: int) -> Optional[List[Move]]:
        """Secuencia que realiza el ciclo de ranuras x→y→z (o ``None``)."""
        k = self.k
        cands = [(x, y, z), (y, z, x), (z, x, y)]
        if self.u.flip is not None:
            fl = self.u.flip
            cands += [(int(fl[p]), int(fl[q]), int(fl[r])) for p, q, r in cands]
        best = None
        for p, q, r in cands:
            e = (p * k + q) * k + r
            if self.parent[e] != -1:
                seq = self._sequence(e)
                if best is None or len(seq) < len(best):
                    best = seq
        return best


@dataclass
class OrbitSolveStats:
    cycles: int = 0
    moves: int = 0


class OrbitState:
    """Seguimiento abstracto: ``tgt[s]`` = ranura destino de la pieza que está
    en la ranura ``s`` (leída a través de ``s``)."""

    def __init__(self, universe: SlotUniverse, tgt: Sequence[int]):
        self.u = universe
        self.tgt = np.array(tgt, dtype=np.int64)
        if universe.flip is not None:
            fl = universe.flip
            if not np.array_equal(self.tgt[fl], fl[self.tgt]):
                raise SolverError("estado de órbita inconsistente con las orientaciones")

    def solved_position(self, p: int) -> bool:
        r = self.u.ref[p]
        return int(self.tgt[r]) == r

    def apply_cycle(self, x: int, y: int, z: int) -> None:
        t = self.tgt
        tx, ty, tz = int(t[x]), int(t[y]), int(t[z])
        t[y], t[z], t[x] = tx, ty, tz
        if self.u.flip is not None:
            fl = self.u.flip
            fx, fy, fz = int(fl[x]), int(fl[y]), int(fl[z])
            t[fy], t[fz], t[fx] = int(fl[tx]), int(fl[ty]), int(fl[tz])


def solve_orbit(state: OrbitState, table: CycleOperatorTable, apply: Callable[[List[Move]], None],
                token: Optional[CancellationToken] = None, buffer_position: int = 0) -> OrbitSolveStats:
    """Resuelve la órbita aplicando 3-ciclos con buffer. ``apply`` recibe cada
    secuencia (debe aplicarla al cubo real y registrarla)."""
    u = state.u
    stats = OrbitSolveStats()
    bp = buffer_position
    b0 = u.ref[bp]
    npos = u.num_positions
    max_iter = 4 * npos + 20

    def unsolved(exclude: Sequence[int]) -> List[int]:
        return [p for p in range(npos) if p not in exclude and not state.solved_position(p)]

    def orientations(p: int) -> List[int]:
        r = u.ref[p]
        return [r] if u.flip is None else [r, int(u.flip[r])]

    for _ in range(max_iter):
        if token is not None:
            token.check()
        if all(state.solved_position(p) for p in range(npos)):
            return stats
        t = int(state.tgt[b0])
        if int(u.position[t]) != bp:
            h1_opts = [t]
        else:
            rest = unsolved([bp])
            if not rest:
                raise SolverError("solo queda el buffer sin resolver: paridad u orientación imposible")
            h1_opts = orientations(rest[0])
        op = None
        for h1 in h1_opts:
            p1 = int(u.position[h1])
            h2_opts: List[int] = []
            t1 = int(state.tgt[h1])
            if int(u.position[t1]) not in (bp, p1):
                h2_opts.append(t1)
            for p in unsolved([bp, p1]):
                h2_opts.extend(orientations(p))
            for p in range(npos):
                if p not in (bp, p1):
                    h2_opts.extend(orientations(p))
            for h2 in h2_opts:
                seq = table.lookup(b0, h1, h2)
                if seq is not None:
                    op = (h1, h2, seq)
                    break
            if op:
                break
        if op is None:
            raise SolverError("no hay 3-ciclo disponible para el buffer")
        h1, h2, seq = op
        apply(seq)
        state.apply_cycle(b0, h1, h2)
        stats.cycles += 1
        stats.moves += len(seq)
    raise SolverError("la resolución de la órbita no converge")
