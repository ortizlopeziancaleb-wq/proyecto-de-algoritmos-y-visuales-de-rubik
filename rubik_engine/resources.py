"""Límites de recursos, estimación de memoria y cancelación cooperativa.

Todas las asignaciones grandes del motor pasan por :func:`ensure_allocation`,
de modo que un tamaño de cubo desmesurado se rechaza *antes* de reservar
memoria. Los límites son configurables (no hay una dimensión máxima fija):
por defecto se usa una fracción de la memoria disponible en la máquina.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Optional


class EngineError(Exception):
    """Clase base de los errores del motor."""


class ResourceLimitError(EngineError):
    """Una operación superaría los límites de recursos configurados."""


class OperationCancelled(EngineError):
    """La operación fue cancelada mediante un :class:`CancellationToken`."""


class TimeLimitExceeded(OperationCancelled):
    """La operación superó su plazo límite."""


_MEM_CACHE = {"t": -1e9, "v": None}


def available_memory_bytes(max_age_s: float = 1.0) -> Optional[int]:
    """Memoria disponible del sistema en bytes, o ``None`` si no se conoce.

    El valor se cachea ``max_age_s`` segundos para que comprobar límites sea
    barato incluso en bucles.
    """
    now = time.monotonic()
    if now - _MEM_CACHE["t"] <= max_age_s:
        return _MEM_CACHE["v"]
    value = _read_available_memory()
    _MEM_CACHE.update(t=now, v=value)
    return value


def _read_available_memory() -> Optional[int]:
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:  # pragma: no cover - depende de la plataforma
        import psutil  # type: ignore

        return int(psutil.virtual_memory().available)
    except Exception:  # pragma: no cover
        pass
    try:  # pragma: no cover
        return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (ValueError, OSError, AttributeError):  # pragma: no cover
        return None


def process_peak_rss_bytes() -> Optional[int]:
    """Pico de memoria residente del proceso (bytes), si la plataforma lo da."""
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux devuelve KiB, macOS bytes.
        import sys

        return int(peak if sys.platform == "darwin" else peak * 1024)
    except Exception:  # pragma: no cover
        return None


_DEFAULT_FRACTION = 0.5
_FALLBACK_BUDGET = 1 << 30  # 1 GiB si no se conoce la memoria disponible


@dataclass(frozen=True)
class ResourceLimits:
    """Límites configurables.

    * ``max_memory_bytes``: presupuesto para una única asignación de estado o
      tabla. ``None`` = ``memory_fraction`` de la memoria disponible.
    * ``max_dimension``: límite opcional de N (``None`` = sin límite fijo; la
      memoria es la que manda).
    * ``max_moves``: longitud máxima de una secuencia aplicada de una vez.
    * ``time_limit_s``: plazo por defecto para resolver (``None`` = sin plazo).
    """

    max_memory_bytes: Optional[int] = None
    memory_fraction: float = _DEFAULT_FRACTION
    max_dimension: Optional[int] = None
    max_moves: int = 50_000_000
    time_limit_s: Optional[float] = None

    def memory_budget(self) -> int:
        if self.max_memory_bytes is not None:
            return int(self.max_memory_bytes)
        avail = available_memory_bytes()
        if avail is None:
            return _FALLBACK_BUDGET
        return max(int(avail * self.memory_fraction), 16 << 20)

    def with_changes(self, **kwargs) -> "ResourceLimits":
        return replace(self, **kwargs)


_default_limits = ResourceLimits()
_limits_lock = threading.Lock()


def get_default_limits() -> ResourceLimits:
    return _default_limits


def set_default_limits(limits: ResourceLimits) -> None:
    """Cambia los límites globales usados cuando no se pasan explícitamente."""
    global _default_limits
    with _limits_lock:
        _default_limits = limits


def estimate_state_bytes(n: int) -> int:
    """Bytes de un estado N×N×N (uint8, 6·N²)."""
    return 6 * n * n


def estimate_working_bytes(n: int) -> int:
    """Estimación de memoria de trabajo para manipular un cubo de lado N.

    Incluye el estado, una copia, la permutación de una cara exterior en
    índices enteros (la operación más grande que hace el motor de movimientos)
    y la tabla de imágenes de un cubo etiquetado que usan algunos validadores.
    """
    idx_bytes = 4 if 6 * n * n < 2**31 else 8
    state = estimate_state_bytes(n)
    face_perm = 2 * (n * n + 4 * n) * idx_bytes
    return 2 * state + face_perm


def describe_bytes(num: float) -> str:
    for unit in ("B", "KiB", "MiB", "GiB", "TiB", "PiB"):
        if abs(num) < 1024 or unit == "PiB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{int(num)} B"
        num /= 1024
    return f"{num:.1f} PiB"  # pragma: no cover


def check_dimension(n: int, limits: Optional[ResourceLimits] = None) -> int:
    """Comprueba que se puede trabajar con un cubo de lado ``n``.

    Devuelve los bytes estimados; lanza :class:`ResourceLimitError` si no.
    """
    if not isinstance(n, (int,)) or isinstance(n, bool):
        raise TypeError("la dimensión debe ser un entero")
    if n < 1:
        raise ValueError("la dimensión debe ser >= 1")
    limits = limits or get_default_limits()
    if limits.max_dimension is not None and n > limits.max_dimension:
        raise ResourceLimitError(
            f"N={n} supera el límite configurado max_dimension={limits.max_dimension}"
        )
    need = estimate_working_bytes(n)
    ensure_allocation(need, f"cubo {n}x{n}x{n}", limits)
    return need


def ensure_allocation(num_bytes: int, what: str, limits: Optional[ResourceLimits] = None) -> None:
    """Lanza :class:`ResourceLimitError` si ``num_bytes`` excede el presupuesto."""
    limits = limits or get_default_limits()
    budget = limits.memory_budget()
    if num_bytes > budget:
        raise ResourceLimitError(
            f"{what}: se necesitan ~{describe_bytes(num_bytes)} y el presupuesto "
            f"configurado es {describe_bytes(budget)}"
        )


@dataclass
class CancellationToken:
    """Token de cancelación cooperativa con plazo opcional.

    Los bucles largos llaman a :meth:`check`, que lanza
    :class:`OperationCancelled` o :class:`TimeLimitExceeded`.
    """

    time_limit_s: Optional[float] = None
    _event: threading.Event = field(default_factory=threading.Event, repr=False)
    _start: float = field(default_factory=time.monotonic, repr=False)

    @property
    def deadline(self) -> Optional[float]:
        if self.time_limit_s is None:
            return None
        return self._start + self.time_limit_s

    def cancel(self) -> None:
        self._event.set()

    @property
    def cancelled(self) -> bool:
        return self._event.is_set()

    def elapsed(self) -> float:
        return time.monotonic() - self._start

    def remaining(self) -> Optional[float]:
        d = self.deadline
        return None if d is None else d - time.monotonic()

    def expired(self) -> bool:
        d = self.deadline
        return d is not None and time.monotonic() > d

    def check(self) -> None:
        if self._event.is_set():
            raise OperationCancelled("operación cancelada")
        d = self.deadline
        if d is not None and time.monotonic() > d:
            raise TimeLimitExceeded(f"se superó el plazo de {self.time_limit_s:.3f} s")

