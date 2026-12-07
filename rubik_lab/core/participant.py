"""Participantes de una prueba (solucionadores, agentes de IA…)."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional

from rubik_engine import CancellationToken

from .control import ExecutionControl, TrialStopped


class ControlledToken(CancellationToken):
    """Token de cancelación del motor enlazado al control de la prueba."""

    def __init__(self, control: ExecutionControl, time_limit_s: Optional[float] = None):
        super().__init__(time_limit_s)
        self._control = control

    @property
    def cancelled(self) -> bool:  # type: ignore[override]
        return super().cancelled or self._control.stopped

    def check(self) -> None:
        if self._control.stopped:
            raise TrialStopped(self._control.stop_reason or "detenida")
        super().check()


@dataclass
class ParticipantContext:
    control: ExecutionControl
    time_limit_s: Optional[float] = None
    log: Any = None  # callable(str) opcional
    private: dict = field(default_factory=dict)  # solo para participantes del propio laboratorio

    def emit(self, msg: str) -> None:
        if self.log is not None:
            try:
                self.log(msg)
            except Exception:  # pragma: no cover
                pass


class Participant(ABC):
    #: "solver", "agent", "reference", "manual"
    kind: str = "agent"
    #: ¿Es un intento de resolución? (False para el modo de referencia)
    is_solver_result: bool = True

    def __init__(self, name: str):
        self.name = name
        self.id = f"{self.kind}:{name}:{uuid.uuid4().hex[:6]}"

    @abstractmethod
    def run(self, gateway, context: ParticipantContext) -> None:
        """Interactúa con el entorno solo a través de ``gateway``."""

    def describe(self) -> dict:
        return {"id": self.id, "name": self.name, "kind": self.kind}
