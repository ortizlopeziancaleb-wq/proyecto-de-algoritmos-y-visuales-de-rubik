"""Solucionador N×N×N por etapas con conmutadores puros.

Etapas (en este orden):

1. **Esquema de colores**: centros fijos (N impar) o esquina DBL (N par).
2. **Paridad de wings**: si la permutación de una órbita de wings es impar,
   un único giro de cuarto de una capa interna la vuelve par (rompe centros,
   que aún no están resueltos).
3. **Agrupación de centros**: por órbita (24 piezas), 3-ciclos puros
   ``[X, U·Y·U']`` (X, Y capas internas). Como las piezas del mismo color son
   indistinguibles se asignan destinos con permutación par.
4. **Esquinas**: solucionador óptimo del grupo de esquinas (giros
   exteriores, que mantienen los centros agrupados en su cara).
5. **Aristas (wings)**: por órbita, 3-ciclos puros ``[capa, U R U']`` que no
   tocan centros ni esquinas.
6. **Aristas centrales** (N impar): 3-ciclos puros ``[M, U R U']`` con
   orientación. Su paridad es par por el invariante esquinas/aristas.

Cada ciclo base se mide sobre el modelo geométrico (pureza comprobada) antes
de usarse, y la solución completa se verifica al final.

Limitaciones: correcto para cualquier estado válido, pero **no optimiza la
longitud**. Medido: ≈ 300 giros en 4×4, ≈ 520 en 5×5, ≈ 2 700 en 10×10 y
del orden de 32·N² para N grande. El tiempo crece aproximadamente como
O(N³–N⁴) (N=30 ≈ 7–8 s en una CPU actual); para N muy grandes use el plazo
del contexto para acotarlo.
"""

from __future__ import annotations

import time
from typing import Callable, List, Tuple

import numpy as np

from .cube_moves import Move, MoveEngine, get_engine, simplify_moves
from .cube_pieces import (
    InvalidCubeState,
    PieceModel,
    center_rotations,
    detect_scheme,
    get_piece_model,
    permutation_parity,
    read_midges,
    read_wing_orbit,
)
from .cube_state import CubeState
from .cube_validator import validate_state
from .orbit_solver import CycleOperatorTable, OrbitState, SlotUniverse, measure_pure_cycle, solve_orbit
from .resources import ResourceLimitError
from .solver_2x2 import solve_corners
from .solver_interface import SolveContext, SolveResult, Solver, SolverError, StageReport

_POS_FACE = {0: "R", 1: "U", 2: "F"}


def _outer_setups() -> List[Move]:
    return [Move(f, 1, 1, t) for f in "URFDLB" for t in (1, 2, 3)]


def _layer_setups(n: int, layers) -> List[Move]:
    out = []
    for axis in range(3):
        face = _POS_FACE[axis]
        for layer in sorted(set(layers)):
            if 0 < layer < n - 1:
                d = n - layer
                out += [Move(face, d, d, t) for t in (1, 2, 3)]
    return out


def _x_layer(n: int, layer: int, turns: int = 1) -> Move:
    """Giro de la capa ``layer`` (0 = L … n-1 = R) del eje x en el sentido de R."""
    return Move("R", n - layer, n - layer, turns)


class _Work:
    """Estado de trabajo + registro de movimientos."""

    def __init__(self, state: CubeState, engine: MoveEngine, context: SolveContext):
        self.state = state
        self.engine = engine
        self.context = context
        self.moves: List[Move] = []
        self.max_moves = context.limits.max_moves

    def apply(self, seq: List[Move]) -> None:
        self.engine.apply_sequence(self.state.data, seq)
        self.moves.extend(seq)
        if len(self.moves) > self.max_moves:
            raise ResourceLimitError(f"la solución supera max_moves={self.max_moves}")

    @property
    def flat(self) -> np.ndarray:
        return self.state.data.reshape(-1)


# --------------------------------------------------------------------- centros

def center_base_cycle(engine: MoveEngine, universe: SlotUniverse, rep: Tuple[int, int]):
    n = engine.n
    U1, U3 = Move("U", 1, 1, 1), Move("U", 1, 1, 3)
    for (r0, c0) in center_rotations(n, *rep):
        for q in (r0, n - 1 - r0):
            p = c0
            if q == p or not (0 < p < n - 1) or not (0 < q < n - 1):
                continue
            for tx in (1, 3):
                for ty in (1, 3):
                    X, Y = _x_layer(n, p, tx), _x_layer(n, q, ty)
                    seq = [X, U1, Y, U3, X.inverse(), U1, Y.inverse(), U3]
                    cyc = measure_pure_cycle(engine, universe, seq)
                    if cyc is not None:
                        return seq, cyc
    raise SolverError(f"no se encontró un 3-ciclo de centros para la órbita {rep}")


def assign_center_homes(flat: np.ndarray, slots, scheme: np.ndarray, n: int) -> List[int]:
    """Destino de cada pieza de centro (permutación par, mínimo movimiento)."""
    nn = n * n
    k = len(slots)
    color = [int(flat[s]) for s in slots]
    face = [s // nn for s in slots]
    color_face = {int(scheme[f]): f for f in range(6)}
    home = [-1] * k
    free = {f: [] for f in range(6)}
    for i in range(k):
        if color[i] == int(scheme[face[i]]):
            home[i] = i
        else:
            free[face[i]].append(i)
    for i in range(k):
        if home[i] < 0:
            f = color_face[color[i]]
            if not free[f]:
                raise InvalidCubeState("recuento de colores de centros incoherente")
            home[i] = free[f].pop()
    if permutation_parity(home):
        misplaced = [i for i in range(k) if home[i] != i]
        done = False
        for a in misplaced:
            for b in misplaced:
                if a < b and color[a] == color[b]:
                    home[a], home[b] = home[b], home[a]
                    done = True
                    break
            if done:
                break
        if not done:
            a = misplaced[0]
            for b in range(k):
                if home[b] == b and color[b] == color[a]:
                    home[a], home[b] = b, home[a]
                    done = True
                    break
        if not done or permutation_parity(home):  # pragma: no cover
            raise SolverError("no se pudo ajustar la paridad de los centros")
    return home


# ------------------------------------------------------------------- el solver

class StagedCommutatorSolver(Solver):
    name = "staged-commutator"
    description = ("Solucionador N×N por etapas: paridad de wings, centros, esquinas (óptimo 2x2), "
                   "wings y aristas centrales con 3-ciclos puros verificados.")
    min_n = 2
    max_n = None
    optimal = False
    limitations = ("Correcto para todo estado válido, pero las soluciones son largas (≈ 300 giros "
                   "en 4x4, ≈ 520 en 5x5, ≈ 32·N² para N grande) porque cada pieza se coloca con un "
                   "3-ciclo de 8 giros más preparación. No es el método de reducción clásico ni "
                   "busca soluciones cortas. Tiempo ~O(N^3-N^4): N=30 ≈ 7-8 s; N >= 60 puede "
                   "tardar minutos.")

    def estimate(self, n: int) -> dict:
        orbits = max(0, (n - 2) ** 2 // 4)
        wings = max(0, (n - 2) // 2)
        moves = 130 * orbits + 170 * wings + (100 if n % 2 else 10)
        return {"approx_moves": moves, "center_orbits": orbits, "wing_orbits": wings}

    def solve(self, state: CubeState, context: SolveContext) -> SolveResult:
        n = state.n
        if n < 2:
            raise SolverError("se requiere N >= 2")
        t_start = time.perf_counter()
        report = validate_state(state)
        report.raise_if_invalid()
        engine = get_engine(n)
        model = get_piece_model(n)
        work = _Work(state.copy(), engine, context)
        scheme = detect_scheme(work.flat, model)
        stages: List[StageReport] = []

        def stage(name: str, fn: Callable[[], str]) -> None:
            context.check()
            t0 = time.perf_counter()
            before = len(work.moves)
            notes = fn() or ""
            stages.append(StageReport(name, len(work.moves) - before, time.perf_counter() - t0, notes))

        total_units = max(1, len(model.center_orbits) + len(model.wing_orbits) + 3)
        done_units = [0]

        def tick(label: str) -> None:
            done_units[0] += 1
            context.report(label, done_units[0] / total_units)

        stage("paridad de wings", lambda: self._wing_parity(work, model, scheme))
        stage("centros", lambda: self._centers(work, model, scheme, tick))
        stage("esquinas", lambda: self._corners(work, scheme, tick))
        stage("wings", lambda: self._wings(work, model, scheme, tick))
        stage("aristas centrales", lambda: self._midges(work, model, scheme, tick))

        if not work.state.is_solved():  # pragma: no cover - comprobación de integridad
            raise SolverError("el solucionador por etapas no dejó el cubo resuelto")
        raw = len(work.moves)
        moves = simplify_moves(work.moves, n)
        context.report("fin", 1.0)
        return SolveResult(self.name, n, moves, time.perf_counter() - t_start, stages,
                           {"raw_moves": raw, "scheme": scheme.tolist()})

    # ------------------------------------------------------------------ etapas
    @staticmethod
    def _wing_parity(work: _Work, model: PieceModel, scheme: np.ndarray) -> str:
        fixed = []
        for orbit in model.wing_orbits:
            perm = read_wing_orbit(work.flat, model, scheme, orbit)
            if permutation_parity(perm):
                work.apply([_x_layer(model.n, orbit.k)])
                fixed.append(orbit.k)
        return f"órbitas corregidas: {fixed}" if fixed else "sin paridad impar"

    @staticmethod
    def _centers(work: _Work, model: PieceModel, scheme: np.ndarray, tick) -> str:
        n = model.n
        cycles = 0
        for orbit in model.center_orbits:
            work.context.check()
            universe = SlotUniverse([(s,) for s in orbit.slots])
            home = assign_center_homes(work.flat, orbit.slots, scheme, n)
            if any(home[i] != i for i in range(len(home))):
                base, cyc = center_base_cycle(work.engine, universe, orbit.rep)
                i, j = orbit.rep
                setups = _outer_setups() + _layer_setups(n, (i, j, n - 1 - i, n - 1 - j))
                table = CycleOperatorTable(work.engine, universe, base, cyc, setups)
                st = OrbitState(universe, home)
                stats = solve_orbit(st, table, work.apply, work.context.token)
                cycles += stats.cycles
            colors = work.flat[list(orbit.slots)]
            nn = n * n
            expected = scheme[np.array(orbit.slots) // nn]
            if not np.array_equal(colors, expected):  # pragma: no cover
                raise SolverError(f"centros de la órbita {orbit.rep} sin resolver")
            tick("centros")
        return f"{len(model.center_orbits)} órbitas, {cycles} ciclos"

    @staticmethod
    def _corners(work: _Work, scheme: np.ndarray, tick) -> str:
        seq = solve_corners(work.state, scheme, work.context.token)
        work.apply(seq)
        tick("esquinas")
        return "óptimo con DBL fija" if seq else "ya resueltas"

    @staticmethod
    def _wings(work: _Work, model: PieceModel, scheme: np.ndarray, tick) -> str:
        n = model.n
        cycles = 0
        U1, U3, R1, R3 = Move("U"), Move("U", 1, 1, 3), Move("R"), Move("R", 1, 1, 3)
        for orbit in model.wing_orbits:
            work.context.check()
            universe = SlotUniverse(orbit.slots)
            tgt = read_wing_orbit(work.flat, model, scheme, orbit)
            if permutation_parity(tgt):  # pragma: no cover
                raise SolverError(f"órbita de wings k={orbit.k} con paridad impar tras corregirla")
            if any(tgt[i] != i for i in range(len(tgt))):
                X = _x_layer(n, orbit.k)
                base = [X, U1, R1, U3, X.inverse(), U1, R3, U3]
                cyc = measure_pure_cycle(work.engine, universe, base)
                if cyc is None:  # pragma: no cover
                    raise SolverError(f"el ciclo base de wings k={orbit.k} no es puro")
                setups = _outer_setups() + _layer_setups(n, (orbit.k, n - 1 - orbit.k))
                table = CycleOperatorTable(work.engine, universe, base, cyc, setups)
                stats = solve_orbit(OrbitState(universe, tgt), table, work.apply, work.context.token)
                cycles += stats.cycles
            tick("wings")
        return f"{len(model.wing_orbits)} órbitas, {cycles} ciclos"

    @staticmethod
    def _midges(work: _Work, model: PieceModel, scheme: np.ndarray, tick) -> str:
        if model.midge_slots is None:
            tick("aristas centrales")
            return "no aplica (N par)"
        n = model.n
        ep, eo = read_midges(work.flat, model, scheme)
        if permutation_parity(ep) or sum(eo) % 2:  # pragma: no cover - el validador lo impide
            raise SolverError("aristas centrales con paridad imposible")
        slots = list(model.midge_slots) + [(b, a) for a, b in model.midge_slots]
        universe = SlotUniverse(slots)
        nn = n * n
        home = {tuple(int(scheme[s // nn]) for s in slot): i for i, slot in enumerate(slots)}
        tgt = [home[(int(work.flat[a]), int(work.flat[b]))] for a, b in slots]
        cycles = 0
        if any(tgt[i] != i for i in range(len(tgt))):
            mid = n // 2
            X = _x_layer(n, mid)
            U1, U3, R1, R3 = Move("U"), Move("U", 1, 1, 3), Move("R"), Move("R", 1, 1, 3)
            base = [X, U1, R1, U3, X.inverse(), U1, R3, U3]
            cyc = measure_pure_cycle(work.engine, universe, base)
            if cyc is None:  # pragma: no cover
                raise SolverError("el ciclo base de aristas centrales no es puro")
            setups = _outer_setups() + _layer_setups(n, (mid,))
            table = CycleOperatorTable(work.engine, universe, base, cyc, setups)
            stats = solve_orbit(OrbitState(universe, tgt), table, work.apply, work.context.token)
            cycles = stats.cycles
        tick("aristas centrales")
        return f"{cycles} ciclos"
