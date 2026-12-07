"""Modos de evaluación.

Modo de referencia (validación del motor)
    Se conserva la mezcla, se calcula su inversa y se comprueba que el motor
    de movimientos recupera **exactamente** el estado original. Sirve para
    validar el motor; **no es una resolución** y nunca se informa como tal
    (``is_solver_result = False``).

Modo de resolución real
    El solucionador recibe solo una copia del estado mezclado (sin mezcla ni
    semilla). Su solución se aplica a otra copia del estado y se comprueba que
    las seis caras quedan uniformes.
"""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from typing import Optional

from .cube_moves import format_moves, get_engine, invert_moves
from .cube_scrambler import Scramble, Scrambler
from .cube_state import CubeState
from .cube_validator import verify_solution
from .resources import CancellationToken, ResourceLimits, check_dimension, get_default_limits
from .solver_interface import SolveContext, Solver, get_solver, run_solver


@dataclass
class ReferenceReport:
    n: int
    scramble_length: int
    seed: int
    scramble_kind: str
    recovered_original: bool
    scrambled_differs: bool
    moves_executed: int
    duration_s: float
    mode: str = "reference"
    is_solver_result: bool = False
    note: str = ("Modo de referencia: valida el motor de movimientos invirtiendo la mezcla. "
                 "No constituye una resolución del cubo.")

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def run_reference_mode(n: int, scramble_length: Optional[int] = None, seed: Optional[int] = None,
                       kind: str = "wca", limits: Optional[ResourceLimits] = None) -> ReferenceReport:
    check_dimension(n, limits)
    t0 = time.perf_counter()
    original = CubeState(n, limits=limits)
    scramble = Scrambler(seed).generate(n, scramble_length, kind)
    state = original.copy()
    eng = get_engine(n)
    eng.apply_sequence(state.data, scramble.moves)
    differs = state != original
    eng.apply_sequence(state.data, scramble.inverse())
    return ReferenceReport(n, len(scramble), scramble.seed, kind, state == original, differs,
                           2 * len(scramble), time.perf_counter() - t0)


@dataclass
class RealModeReport:
    n: int
    solver: str
    scramble_length: int
    seed: int
    scramble_kind: str
    status: str  # "solved", "failed", "error", "timeout", "cancelled"
    solved: bool
    solution_length: int = 0
    solve_time_s: float = 0.0
    verify_time_s: float = 0.0
    peak_traced_bytes: Optional[int] = None
    stages: list = field(default_factory=list)
    error: Optional[str] = None
    matches_inverse_scramble: Optional[bool] = None
    solution: Optional[str] = None
    mode: str = "real"
    is_solver_result: bool = True

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def solve_state(state: CubeState, solver: Optional[Solver] = None, time_limit_s: Optional[float] = None,
                options: Optional[dict] = None, measure_memory: bool = False, progress=None):
    """Resuelve un estado (modo real) y devuelve el ``SolveResult`` verificado."""
    solver = solver or get_solver("reference")
    limits = get_default_limits()
    token = CancellationToken(time_limit_s if time_limit_s is not None else limits.time_limit_s)
    ctx = SolveContext(token=token, limits=limits, progress=progress, options=dict(options or {}))
    return run_solver(solver, state, ctx, verify=True, measure_memory=measure_memory)


def run_real_mode(n: int, solver: Optional[Solver] = None, scramble_length: Optional[int] = None,
                  seed: Optional[int] = None, kind: str = "wca", time_limit_s: Optional[float] = None,
                  measure_memory: bool = True, include_solution: bool = False,
                  limits: Optional[ResourceLimits] = None, options: Optional[dict] = None) -> RealModeReport:
    """Mezcla un cubo y pide una solución entregando **solo el estado**."""
    from .resources import OperationCancelled, TimeLimitExceeded

    check_dimension(n, limits)
    solver = solver or get_solver("reference")
    scramble: Scramble = Scrambler(seed).generate(n, scramble_length, kind)
    scrambled = CubeState(n, limits=limits)
    get_engine(n).apply_sequence(scrambled.data, scramble.moves)
    report = RealModeReport(n, solver.name, len(scramble), scramble.seed, kind, "error", False)
    # A partir de aquí el solucionador solo ve `payload`, sin mezcla ni semilla.
    payload = CubeState(n, scrambled.data.copy(), limits=limits)
    try:
        result = solve_state(payload, solver, time_limit_s, options, measure_memory)
    except TimeLimitExceeded as exc:
        report.status, report.error = "timeout", str(exc)
        return report
    except OperationCancelled as exc:
        report.status, report.error = "cancelled", str(exc)
        return report
    except Exception as exc:  # noqa: BLE001
        report.status = "error"
        report.error = f"{type(exc).__name__}: {exc}"
        report.stages = [traceback.format_exc(limit=3)]
        return report
    report.solver = result.solver
    report.solution_length = result.move_count
    report.solve_time_s = result.duration_s
    report.peak_traced_bytes = result.metadata.get("peak_traced_bytes")
    report.stages = [s.to_dict() for s in result.stages]
    # Verificación independiente sobre el estado mezclado original.
    ver = verify_solution(scrambled, result.moves)
    report.verify_time_s = ver.duration_s
    report.solved = bool(ver.solved and result.verified)
    report.status = "solved" if report.solved else "failed"
    if ver.error:
        report.error = ver.error
    report.matches_inverse_scramble = format_moves(result.moves) == format_moves(invert_moves(scramble.moves))
    if include_solution:
        report.solution = format_moves(result.moves)
    return report
