"""Métricas de una prueba y monitor de recursos del proceso."""

from __future__ import annotations

import os
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field, fields
from typing import Optional


def current_rss_bytes() -> Optional[int]:
    """Memoria residente actual del proceso."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE")
    except Exception:
        pass
    try:  # pragma: no cover
        import psutil  # type: ignore

        return int(psutil.Process().memory_info().rss)
    except Exception:  # pragma: no cover
        return None


def peak_rss_bytes() -> Optional[int]:
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak if sys.platform == "darwin" else peak * 1024)
    except Exception:  # pragma: no cover
        return None


def cpu_time_s() -> float:
    return time.process_time()


@dataclass
class TrialMetrics:
    """Estadísticas de una prueba. Se actualizan desde el hilo de la prueba y se
    leen desde la interfaz (las lecturas usan :meth:`snapshot`)."""

    participant_id: str = ""
    participant_name: str = ""
    participant_kind: str = ""  # "solver", "agent", "reference", "manual"
    environment: str = "rubik"
    n: int = 0
    mode: str = "real"  # "real" | "reference" | "agent" | "manual"
    scramble_seed: Optional[int] = None
    scramble_length: int = 0
    scramble_kind: str = ""
    condition_key: str = ""
    trial_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    moves: int = 0
    invalid_moves: int = 0
    requests: int = 0
    compute_time_s: float = 0.0  # tiempo de cálculo del solucionador
    paused_time_s: float = 0.0
    status: str = "pending"  # pending, running, solved, unsolved, stopped, timeout, error
    verified: Optional[bool] = None  # comprobación independiente del laboratorio
    is_solver_result: bool = True
    peak_rss_bytes: Optional[int] = None
    state_bytes: int = 0
    error: Optional[str] = None
    notes: str = ""
    _t0: Optional[float] = field(default=None, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def begin(self) -> None:
        with self._lock:
            self.started_at = time.time()
            self._t0 = time.perf_counter()
            self.status = "running"

    def end(self, status: str, verified: Optional[bool] = None, error: Optional[str] = None) -> None:
        with self._lock:
            self.finished_at = time.time()
            self.status = status
            self.verified = verified
            self.error = error
            self.peak_rss_bytes = peak_rss_bytes()
            if self._t0 is not None:
                self._elapsed_final = time.perf_counter() - self._t0

    def add_moves(self, count: int) -> None:
        with self._lock:
            self.moves += count

    def add_invalid(self, count: int = 1) -> None:
        with self._lock:
            self.invalid_moves += count

    def elapsed_s(self) -> float:
        final = getattr(self, "_elapsed_final", None)
        if final is not None:
            return final
        if self._t0 is None:
            return 0.0
        return time.perf_counter() - self._t0

    def active_time_s(self) -> float:
        return max(0.0, self.elapsed_s() - self.paused_time_s)

    def moves_per_second(self) -> float:
        t = self.active_time_s()
        return self.moves / t if t > 0 else 0.0

    def snapshot(self) -> dict:
        with self._lock:
            d = {f.name: getattr(self, f.name) for f in fields(self) if not f.name.startswith("_")}
        d["elapsed_s"] = self.elapsed_s()
        d["active_time_s"] = self.active_time_s()
        d["moves_per_second"] = self.moves_per_second()
        d["current_rss_bytes"] = current_rss_bytes()
        return d

    def to_record(self) -> dict:
        d = self.snapshot()
        d.pop("current_rss_bytes", None)
        return d


def human_bytes(num: Optional[float]) -> str:
    if num is None:
        return "-"
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(num) < 1024 or unit == "TiB":
            return f"{num:.0f} {unit}" if unit == "B" else f"{num:.1f} {unit}"
        num /= 1024
    return "-"  # pragma: no cover
