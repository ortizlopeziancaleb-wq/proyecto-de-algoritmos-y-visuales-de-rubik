"""Participantes que usan el motor de resolución externo (``rubik_engine``).

El laboratorio **no implementa ningún solucionador**: delega en los
solucionadores registrados en el motor a través de su interfaz pública.
"""

from __future__ import annotations

import time
from typing import Optional

from rubik_engine import CubeState, SolveContext, available_solvers, get_solver, run_solver

from ..core.participant import ControlledToken, Participant, ParticipantContext


class SolverParticipant(Participant):
    """Solucionador del motor en modo real.

    1. Obtiene el estado actual por la pasarela (no recibe la mezcla).
    2. Pide la solución al motor.
    3. Aplica los movimientos por la pasarela (visibles, pausables).
    El laboratorio comprueba de forma independiente si el cubo queda resuelto.
    """

    kind = "solver"

    def __init__(self, solver_name: str = "reference", options: Optional[dict] = None):
        if solver_name not in available_solvers():
            raise ValueError(f"solucionador desconocido {solver_name!r}; disponibles: {available_solvers()}")
        super().__init__(f"solver:{solver_name}")
        self.solver_name = solver_name
        self.options = dict(options or {})
        self.last_result = None

    def run(self, gateway, context: ParticipantContext) -> None:
        dims = gateway.dimensions()
        n = int(dims["n"])
        state = CubeState.from_facelets(n, gateway.get_state("facelets"))
        token = ControlledToken(context.control, context.time_limit_s)
        context.emit(f"Calculando solución con '{self.solver_name}' (N={n})…")
        t0 = time.perf_counter()
        ctx = SolveContext(token=token, options=self.options,
                           progress=lambda stage, frac: context.emit(f"  {stage}: {frac:.0%}")
                           if frac in (0.0, 1.0) else None)
        result = run_solver(get_solver(self.solver_name), state, ctx, verify=True)
        gateway.metrics.compute_time_s = time.perf_counter() - t0
        self.last_result = result
        context.emit(f"Solución de {result.move_count} movimientos calculada en "
                     f"{gateway.metrics.compute_time_s:.3f} s (verificación del motor: {result.verified}).")
        gateway.metrics.notes = f"solver={result.solver}; etapas=" + ", ".join(
            f"{s.name}:{s.moves}" for s in result.stages)
        gateway.apply_moves([str(m) for m in result.moves])


class EngineReferenceParticipant(Participant):
    """Modo de referencia: aplica la inversa de la mezcla para **validar el
    motor de movimientos**. No es una resolución y se registra como tal."""

    kind = "reference"
    is_solver_result = False

    def __init__(self):
        super().__init__("engine-reference")

    def run(self, gateway, context: ParticipantContext) -> None:
        inverse = context.private.get("inverse_scramble")
        if inverse is None:
            raise RuntimeError("no hay mezcla registrada para el modo de referencia")
        context.emit(f"Modo de referencia: aplicando la inversa de la mezcla ({len(inverse)} giros). "
                     "Esto valida el motor; no es una resolución.")
        gateway.apply_moves(inverse)


class ManualParticipant(Participant):
    """Marcador para movimientos introducidos por el usuario."""

    kind = "manual"
    is_solver_result = False

    def __init__(self):
        super().__init__("usuario")

    def run(self, gateway, context: ParticipantContext) -> None:  # pragma: no cover - no se ejecuta
        return None
