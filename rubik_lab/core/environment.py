"""Interfaz genérica de entorno de pruebas.

El laboratorio no está atado a los cubos Rubik: cualquier entorno que
implemente :class:`Environment` puede usar el mismo sistema de control de
ejecución, pasarela para agentes, métricas y registro de resultados.
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


@dataclass
class StepResult:
    """Resultado de aplicar una o varias acciones."""

    applied: int
    invalid: int = 0
    error: Optional[str] = None
    solved: bool = False

    def to_dict(self) -> dict:
        return {"applied": self.applied, "invalid": self.invalid, "error": self.error, "solved": self.solved}


@dataclass
class MoveEvent:
    seq: int
    action: str
    version: int  # versión del estado tras aplicar el lote que contiene esta acción


class Environment(ABC):
    """Entorno de pruebas: estado observable, acciones legales y objetivo."""

    #: Identificador del tipo de entorno (``"rubik"``…).
    kind: str = "abstract"

    def __init__(self):
        self.lock = threading.RLock()
        self.version = 0  # se incrementa en cada cambio de estado
        self._events: List[MoveEvent] = []
        self._event_seq = 0
        self.max_events = 100_000

    # ---------------------------------------------------------- obligatorios
    @abstractmethod
    def describe(self) -> Dict[str, Any]:
        """Descripción pública (dimensiones, etc.). No debe revelar la solución."""

    @abstractmethod
    def observe(self, fmt: str = "default") -> Any:
        """Observación del estado actual."""

    @abstractmethod
    def legal_actions(self, enumerate_all: bool = False) -> Dict[str, Any]:
        """Acciones legales (descripción o lista)."""

    @abstractmethod
    def _apply(self, actions: Any) -> List[str]:
        """Valida y aplica acciones de forma atómica; devuelve las acciones
        aplicadas normalizadas o lanza ``ValueError`` sin cambiar nada."""

    @abstractmethod
    def is_solved(self) -> bool:
        """Objetivo alcanzado, comprobado por el propio laboratorio."""

    @abstractmethod
    def reset(self) -> None:
        """Vuelve al estado inicial de la prueba."""

    # ------------------------------------------------------------- comunes
    def step(self, actions: Any) -> StepResult:
        """Aplica una acción o secuencia (atómica: o todas o ninguna)."""
        with self.lock:
            try:
                applied = self._apply(actions)
            except ValueError as exc:
                return StepResult(0, invalid=1, error=str(exc), solved=self.is_solved())
            n = len(applied)
            for a in applied:  # una versión por acción: el visor puede seguirlas una a una
                self.version += 1
                self._event_seq += 1
                self._events.append(MoveEvent(self._event_seq, str(a), self.version))
            if len(self._events) > 2 * self.max_events:
                del self._events[: len(self._events) - self.max_events]
            return StepResult(n, solved=self.is_solved())

    def events_since(self, seq: int) -> List[MoveEvent]:
        """Acciones aplicadas con número de secuencia > ``seq`` (para el motor visual)."""
        with self.lock:
            if not self._events or self._events[-1].seq <= seq:
                return []
            if self._events[0].seq > seq + 1:
                raise LookupError("eventos perdidos; es necesario resincronizar")
            lo = seq + 1 - self._events[0].seq
            return list(self._events[lo:])

    @property
    def last_event_seq(self) -> int:
        return self._event_seq

    def clear_events(self) -> None:
        with self.lock:
            self._events.clear()
