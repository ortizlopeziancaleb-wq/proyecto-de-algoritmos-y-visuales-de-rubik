"""Control de ejecución de pruebas en segundo plano.

:class:`ExecutionControl` implementa iniciar / pausar / reanudar / detener /
paso a paso de forma cooperativa: el participante (a través de la pasarela)
llama a :meth:`ExecutionControl.checkpoint` antes de cada acción.

:class:`TrialRunner` ejecuta una función de prueba en un hilo propio para no
bloquear la interfaz gráfica.
"""

from __future__ import annotations

import threading
import time
import traceback
from enum import Enum
from typing import Callable, Optional


class RunState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    PAUSED = "paused"
    STOPPING = "stopping"
    FINISHED = "finished"


class TrialStopped(Exception):
    """La prueba fue detenida por el usuario o por un límite."""


class ExecutionControl:
    """Estado de control compartido entre la interfaz y el hilo de la prueba."""

    def __init__(self):
        self._cond = threading.Condition()
        self.state = RunState.IDLE
        self._step_budget = 0
        self._stop_reason: Optional[str] = None
        self._paused_total = 0.0
        self._paused_since: Optional[float] = None
        self.stop_event = threading.Event()

    # ------------------------------------------------- llamadas desde la GUI
    def start(self, paused: bool = False) -> None:
        with self._cond:
            self.state = RunState.PAUSED if paused else RunState.RUNNING
            self._paused_since = time.monotonic() if paused else None
            self._cond.notify_all()

    def pause(self) -> None:
        with self._cond:
            if self.state == RunState.RUNNING:
                self.state = RunState.PAUSED
                self._paused_since = time.monotonic()
                self._cond.notify_all()

    def resume(self) -> None:
        with self._cond:
            if self.state == RunState.PAUSED:
                self._close_pause()
                self.state = RunState.RUNNING
                self._step_budget = 0
                self._cond.notify_all()

    def step(self, count: int = 1) -> None:
        """Permite ``count`` acciones y vuelve a pausar."""
        with self._cond:
            if self.state == RunState.RUNNING:
                self.state = RunState.PAUSED
                self._paused_since = time.monotonic()
            if self.state == RunState.PAUSED:
                self._step_budget += max(1, int(count))
                self._cond.notify_all()

    def stop(self, reason: str = "detenida por el usuario") -> None:
        with self._cond:
            if self.state not in (RunState.FINISHED,):
                self._close_pause()
                self.state = RunState.STOPPING
                self._stop_reason = reason
                self.stop_event.set()
                self._cond.notify_all()

    def finish(self) -> None:
        with self._cond:
            self._close_pause()
            self.state = RunState.FINISHED
            self._cond.notify_all()

    # ---------------------------------------- llamadas desde el participante
    def checkpoint(self) -> None:
        """Bloquea mientras la prueba está en pausa; lanza :class:`TrialStopped`
        si se detuvo. Consume un paso del modo paso a paso."""
        with self._cond:
            while True:
                if self.state in (RunState.STOPPING, RunState.FINISHED):
                    raise TrialStopped(self._stop_reason or "prueba finalizada")
                if self.state == RunState.RUNNING or self.state == RunState.IDLE:
                    return
                if self.state == RunState.PAUSED and self._step_budget > 0:
                    self._step_budget -= 1
                    return
                self._cond.wait(0.5)

    @property
    def stop_reason(self) -> Optional[str]:
        return self._stop_reason

    @property
    def stopped(self) -> bool:
        return self.stop_event.is_set()

    def paused_time(self) -> float:
        with self._cond:
            extra = time.monotonic() - self._paused_since if self._paused_since is not None else 0.0
            return self._paused_total + extra

    def _close_pause(self) -> None:
        if self._paused_since is not None:
            self._paused_total += time.monotonic() - self._paused_since
            self._paused_since = None


class TrialRunner:
    """Ejecuta ``target(control)`` en un hilo y notifica al terminar."""

    def __init__(self, target: Callable[[ExecutionControl], object],
                 on_finish: Optional[Callable[[object, Optional[BaseException]], None]] = None,
                 name: str = "trial"):
        self.control = ExecutionControl()
        self._target = target
        self._on_finish = on_finish
        self._thread: Optional[threading.Thread] = None
        self.result: object = None
        self.error: Optional[BaseException] = None
        self.traceback: Optional[str] = None
        self.name = name

    def start(self, paused: bool = False) -> None:
        if self._thread is not None:
            raise RuntimeError("la prueba ya se inició")
        self.control.start(paused)
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            self.result = self._target(self.control)
        except BaseException as exc:  # noqa: BLE001 - se informa al terminar
            self.error = exc
            self.traceback = traceback.format_exc()
        finally:
            self.control.finish()
            if self._on_finish is not None:
                try:
                    self._on_finish(self.result, self.error)
                except Exception:  # pragma: no cover
                    traceback.print_exc()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def join(self, timeout: Optional[float] = None) -> bool:
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    # Atajos de control
    def pause(self) -> None:
        self.control.pause()

    def resume(self) -> None:
        self.control.resume()

    def step(self, count: int = 1) -> None:
        self.control.step(count)

    def stop(self, reason: str = "detenida por el usuario") -> None:
        self.control.stop(reason)
