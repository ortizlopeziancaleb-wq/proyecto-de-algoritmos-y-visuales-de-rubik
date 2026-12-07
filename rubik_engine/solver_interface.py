"""Interfaz común para los algoritmos de resolución y registro de solucionadores.

Contrato
--------
* ``Solver.solve(state, context)`` recibe **solo** un :class:`CubeState`
  (una copia: el solucionador puede modificarla) y un :class:`SolveContext`
  con límites, token de cancelación y callback de progreso. Nunca recibe la
  mezcla ni su semilla.
* Devuelve un :class:`SolveResult` con la secuencia de movimientos. Quien
  llama es responsable de verificarla (``cube_validator.verify_solution``);
  :func:`run_solver` lo hace siempre.
* Para añadir un algoritmo: subclase de :class:`Solver` + ``register_solver``.
"""

from __future__ import annotations

import time
import tracemalloc
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .cube_moves import Move, format_moves
from .cube_state import CubeState
from .resources import CancellationToken, EngineError, ResourceLimits, get_default_limits


class SolverError(EngineError):
    """El solucionador no pudo producir una solución."""


class UnsupportedSize(SolverError):
    """El solucionador no admite este tamaño de cubo."""


ProgressCallback = Callable[[str, float], None]


@dataclass
class SolveContext:
    token: CancellationToken = field(default_factory=CancellationToken)
    limits: ResourceLimits = field(default_factory=get_default_limits)
    progress: Optional[ProgressCallback] = None
    options: dict = field(default_factory=dict)

    def report(self, stage: str, fraction: float) -> None:
        if self.progress is not None:
            try:
                self.progress(stage, max(0.0, min(1.0, fraction)))
            except Exception:  # pragma: no cover - el callback no debe romper el solver
                pass

    def check(self) -> None:
        self.token.check()


@dataclass
class StageReport:
    name: str
    moves: int
    duration_s: float
    notes: str = ""

    def to_dict(self) -> dict:
        return {"name": self.name, "moves": self.moves, "duration_s": self.duration_s, "notes": self.notes}


@dataclass
class SolveResult:
    solver: str
    n: int
    moves: List[Move]
    duration_s: float = 0.0
    stages: List[StageReport] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)
    verified: Optional[bool] = None  # lo rellena quien verifica

    @property
    def move_count(self) -> int:
        return len(self.moves)

    def to_dict(self, include_moves: bool = True, max_moves: int = 200_000) -> dict:
        d = {
            "solver": self.solver,
            "n": self.n,
            "move_count": self.move_count,
            "duration_s": self.duration_s,
            "stages": [s.to_dict() for s in self.stages],
            "metadata": dict(self.metadata),
            "verified": self.verified,
        }
        if include_moves:
            if self.move_count <= max_moves:
                d["moves"] = format_moves(self.moves)
            else:
                d["moves"] = None
                d["moves_truncated"] = True
        return d


@dataclass(frozen=True)
class SolverInfo:
    name: str
    description: str
    min_n: int
    max_n: Optional[int]
    optimal: bool
    limitations: str

    def to_dict(self) -> dict:
        return {"name": self.name, "description": self.description, "min_n": self.min_n,
                "max_n": self.max_n, "optimal": self.optimal, "limitations": self.limitations}


class Solver(ABC):
    """Clase base de los solucionadores."""

    name: str = "abstract"
    description: str = ""
    min_n: int = 1
    max_n: Optional[int] = None
    optimal: bool = False
    limitations: str = ""

    def supports(self, n: int) -> bool:
        return n >= self.min_n and (self.max_n is None or n <= self.max_n)

    def info(self) -> SolverInfo:
        return SolverInfo(self.name, self.description, self.min_n, self.max_n, self.optimal, self.limitations)

    def estimate(self, n: int) -> dict:
        """Estimación orientativa de coste (movimientos/tiempo); puede ser vacía."""
        return {}

    @abstractmethod
    def solve(self, state: CubeState, context: SolveContext) -> SolveResult:
        """Devuelve movimientos que resuelven ``state``. No debe confiar en nada
        más que el propio estado."""


_REGISTRY: Dict[str, Callable[[], Solver]] = {}


def register_solver(name: str, factory: Callable[[], Solver], replace: bool = False) -> None:
    if name in _REGISTRY and not replace:
        raise ValueError(f"ya existe un solucionador llamado {name!r}")
    _REGISTRY[name] = factory


def available_solvers() -> List[str]:
    _ensure_builtin()
    return sorted(_REGISTRY)


def get_solver(name: str = "reference") -> Solver:
    _ensure_builtin()
    try:
        return _REGISTRY[name]()
    except KeyError:
        raise KeyError(f"solucionador desconocido {name!r}; disponibles: {available_solvers()}") from None


def solver_infos() -> List[dict]:
    return [get_solver(n).info().to_dict() for n in available_solvers()]


_builtin_loaded = False


def _ensure_builtin() -> None:
    global _builtin_loaded
    if not _builtin_loaded:
        _builtin_loaded = True
        from . import solver_basic  # noqa: F401  (registra los solucionadores incluidos)


def run_solver(solver: Solver, state: CubeState, context: Optional[SolveContext] = None,
               verify: bool = True, measure_memory: bool = False) -> SolveResult:
    """Ejecuta un solucionador sobre una copia del estado y verifica el resultado.

    Lanza :class:`UnsupportedSize` si no admite el tamaño. Si la verificación
    falla, ``result.verified`` es ``False`` (nunca se marca como resuelto).
    """
    from .cube_validator import verify_solution

    context = context or SolveContext()
    if not solver.supports(state.n):
        raise UnsupportedSize(f"{solver.name} no admite N={state.n}")
    payload = state.copy()  # el solucionador solo ve una copia del estado
    started_tracing = False
    if measure_memory and not tracemalloc.is_tracing():
        tracemalloc.start()
        started_tracing = True
    t0 = time.perf_counter()
    try:
        result = solver.solve(payload, context)
    finally:
        peak = None
        if measure_memory and tracemalloc.is_tracing():
            peak = tracemalloc.get_traced_memory()[1]
        if started_tracing:
            tracemalloc.stop()
    result.duration_s = time.perf_counter() - t0
    if peak is not None:
        result.metadata["peak_traced_bytes"] = peak
    if verify:
        ver = verify_solution(state, result.moves, token=None)
        result.verified = ver.solved
        if ver.error:
            result.metadata["verification_error"] = ver.error
    return result
