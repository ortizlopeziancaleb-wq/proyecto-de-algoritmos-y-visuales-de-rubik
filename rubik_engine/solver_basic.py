"""Solucionador de referencia: elige una estrategia según el tamaño.

==========  ====================================  ===========================
N           Estrategia                            Garantía
==========  ====================================  ===========================
1           trivial (todo 1x1 válido está          —
            resuelto)
2           ``optimal-2x2`` (tabla completa)      óptimo en HTM
3           ``kociemba`` (dos fases)              casi óptimo (19–23 giros)
≥ 4         ``staged-commutator``                 correcto, no optimizado
==========  ====================================  ===========================

Este módulo también registra los solucionadores incluidos en el registro
común (``solver_interface.register_solver``). Para añadir un algoritmo nuevo
basta con registrarlo; el resto del sistema (CLI, JSON, benchmark) lo
descubre por su nombre.
"""

from __future__ import annotations

import time

from .cube_state import CubeState
from .cube_validator import validate_state
from .solver_2x2 import Optimal2x2Solver
from .solver_interface import SolveContext, SolveResult, Solver, StageReport, register_solver
from .solver_kociemba import KociembaSolver
from .solver_staged import StagedCommutatorSolver


class ReferenceSolver(Solver):
    name = "reference"
    description = "Solucionador de referencia: 2x2 óptimo, 3x3 Kociemba, N>=4 por etapas con conmutadores."
    min_n = 1
    max_n = None
    optimal = False
    limitations = ("Delegación por tamaño; hereda las limitaciones de cada estrategia "
                   "(ver optimal-2x2, kociemba y staged-commutator).")

    def strategy_for(self, n: int) -> Solver | None:
        if n == 1:
            return None
        if n == 2:
            return Optimal2x2Solver()
        if n == 3:
            return KociembaSolver()
        return StagedCommutatorSolver()

    def estimate(self, n: int) -> dict:
        s = self.strategy_for(n)
        return {"strategy": s.name if s else "trivial", **(s.estimate(n) if s else {})}

    def solve(self, state: CubeState, context: SolveContext) -> SolveResult:
        strategy = self.strategy_for(state.n)
        if strategy is None:
            t0 = time.perf_counter()
            validate_state(state).raise_if_invalid()
            return SolveResult(self.name, 1, [], time.perf_counter() - t0,
                               [StageReport("trivial", 0, 0.0, "un 1x1x1 válido siempre está resuelto")],
                               {"strategy": "trivial"})
        result = strategy.solve(state, context)
        result.metadata["strategy"] = strategy.name
        result.solver = f"{self.name}/{strategy.name}"
        return result


register_solver("reference", ReferenceSolver, replace=True)
register_solver("optimal-2x2", Optimal2x2Solver, replace=True)
register_solver("kociemba", KociembaSolver, replace=True)
register_solver("staged-commutator", StagedCommutatorSolver, replace=True)
