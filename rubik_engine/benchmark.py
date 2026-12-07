"""Medición de rendimiento.

Cada prueba se ejecuta por defecto en un **subproceso** con tiempo límite
duro (el proceso se termina si lo supera) y, opcionalmente, con límite de
memoria virtual (``RLIMIT_AS``, solo POSIX). Así una prueba de gran tamaño no
puede bloquear el sistema ni el proceso que lanza el benchmark.

Datos registrados por prueba: dimensión, modo, algoritmo, semilla, longitud
de mezcla, longitud de la solución, movimientos ejecutados (mezcla +
solución + verificación), tiempos, memoria (pico de ``tracemalloc`` y RSS
máximo del proceso), resultado de validación y errores.
"""

from __future__ import annotations

import csv
import io
import json
import multiprocessing as mp
import time
import traceback
from dataclasses import asdict, dataclass, field
from typing import Iterable, List, Optional

from .resources import describe_bytes, process_peak_rss_bytes


@dataclass
class BenchmarkRecord:
    n: int
    mode: str
    algorithm: str
    trial: int
    seed: int
    scramble_length: int = 0
    solution_length: int = 0
    moves_executed: int = 0
    solve_time_s: float = 0.0
    total_time_s: float = 0.0
    peak_traced_bytes: Optional[int] = None
    peak_rss_bytes: Optional[int] = None
    validated: bool = False
    status: str = "pending"  # ok, failed, error, timeout, memory
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchmarkConfig:
    sizes: List[int] = field(default_factory=lambda: [2, 3, 4, 5])
    trials: int = 3
    modes: List[str] = field(default_factory=lambda: ["real"])  # "real", "reference"
    solver: str = "reference"
    seed: int = 12345
    scramble_length: Optional[int] = None
    scramble_kind: str = "wca"
    timeout_s: float = 120.0
    memory_limit_bytes: Optional[int] = None
    isolate: bool = True
    solver_options: dict = field(default_factory=dict)


def _run_case(n: int, mode: str, solver_name: str, seed: int, trial: int, scramble_length, kind: str,
              solver_options: dict, solve_time_limit: Optional[float]) -> dict:
    """Ejecuta un caso (en el proceso actual) y devuelve el registro como dict."""
    import tracemalloc

    from .evaluation import run_real_mode, run_reference_mode
    from .solver_interface import get_solver

    rec = BenchmarkRecord(n, mode, solver_name if mode == "real" else "engine-reference", trial, seed)
    t0 = time.perf_counter()
    tracemalloc.start()
    try:
        if mode == "reference":
            r = run_reference_mode(n, scramble_length, seed, kind)
            rec.scramble_length = r.scramble_length
            rec.moves_executed = r.moves_executed
            rec.solve_time_s = r.duration_s
            rec.validated = r.recovered_original
            rec.status = "ok" if r.recovered_original else "failed"
        elif mode == "real":
            solver = get_solver(solver_name)
            r = run_real_mode(n, solver, scramble_length, seed, kind, time_limit_s=solve_time_limit,
                              measure_memory=False, options=solver_options)
            rec.algorithm = r.solver
            rec.scramble_length = r.scramble_length
            rec.solution_length = r.solution_length
            rec.moves_executed = r.scramble_length + 2 * r.solution_length
            rec.solve_time_s = r.solve_time_s
            rec.validated = r.solved
            rec.status = {"solved": "ok"}.get(r.status, r.status)
            rec.error = r.error
        else:
            raise ValueError(f"modo desconocido: {mode}")
    except MemoryError:
        rec.status, rec.error = "memory", "MemoryError"
    except Exception as exc:  # noqa: BLE001
        rec.status = "error"
        rec.error = f"{type(exc).__name__}: {exc}"
        if "ResourceLimitError" in rec.error:
            rec.status = "memory"
    finally:
        rec.peak_traced_bytes = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        rec.peak_rss_bytes = process_peak_rss_bytes()
        rec.total_time_s = time.perf_counter() - t0
    return rec.to_dict()


def _child(conn, args, memory_limit):
    if memory_limit:
        try:
            import resource

            resource.setrlimit(resource.RLIMIT_AS, (memory_limit, memory_limit))
        except Exception:  # pragma: no cover
            pass
    try:
        conn.send(_run_case(*args))
    except BaseException as exc:  # pragma: no cover
        try:
            conn.send({"status": "error", "error": f"{type(exc).__name__}: {exc}",
                       "trace": traceback.format_exc(limit=3)})
        except Exception:
            pass
    finally:
        conn.close()


def run_case_isolated(args: tuple, timeout_s: float, memory_limit: Optional[int] = None) -> dict:
    """Ejecuta ``_run_case(*args)`` en un subproceso con tiempo límite duro."""
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    ctx = mp.get_context(method)
    parent, child = ctx.Pipe(duplex=False)
    proc = ctx.Process(target=_child, args=(child, args, memory_limit), daemon=True)
    t0 = time.perf_counter()
    proc.start()
    child.close()
    result = None
    if parent.poll(timeout_s):
        try:
            result = parent.recv()
        except EOFError:
            result = None
    proc.join(timeout=1.0)
    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=2.0)
        if proc.is_alive():  # pragma: no cover
            proc.kill()
            proc.join()
    if result is None:
        n, mode, solver, seed, trial = args[:5]
        rec = BenchmarkRecord(n, mode, solver, trial, seed, total_time_s=time.perf_counter() - t0)
        if proc.exitcode is None or time.perf_counter() - t0 >= timeout_s:
            rec.status, rec.error = "timeout", f"superó {timeout_s:.1f} s"
        else:
            rec.status = "memory" if memory_limit else "error"
            rec.error = f"el subproceso terminó con código {proc.exitcode}"
        return rec.to_dict()
    return result


def run_benchmark(config: BenchmarkConfig, on_record=None) -> List[BenchmarkRecord]:
    """Ejecuta todas las combinaciones tamaño × modo × prueba de forma consecutiva."""
    records: List[BenchmarkRecord] = []
    for n in config.sizes:
        for mode in config.modes:
            for trial in range(config.trials):
                seed = config.seed + 1000 * n + trial
                args = (n, mode, config.solver, seed, trial, config.scramble_length,
                        config.scramble_kind, config.solver_options,
                        None if config.isolate else config.timeout_s)
                if config.isolate:
                    d = run_case_isolated(args, config.timeout_s, config.memory_limit_bytes)
                else:
                    d = _run_case(*args)
                known = {k: v for k, v in d.items() if k in BenchmarkRecord.__dataclass_fields__}
                base = BenchmarkRecord(n, mode, config.solver, trial, seed)
                for k, v in known.items():
                    setattr(base, k, v)
                records.append(base)
                if on_record:
                    on_record(base)
    return records


def records_to_json(records: Iterable[BenchmarkRecord]) -> str:
    return json.dumps([r.to_dict() for r in records], indent=2, ensure_ascii=False)


def records_to_csv(records: Iterable[BenchmarkRecord]) -> str:
    records = list(records)
    buf = io.StringIO()
    fields = list(BenchmarkRecord.__dataclass_fields__)
    w = csv.DictWriter(buf, fieldnames=fields)
    w.writeheader()
    for r in records:
        w.writerow(r.to_dict())
    return buf.getvalue()


def format_table(records: Iterable[BenchmarkRecord]) -> str:
    rows = [("N", "modo", "algoritmo", "#", "mezcla", "solución", "t_sol(s)", "memoria", "valid.", "estado")]
    for r in records:
        mem = describe_bytes(r.peak_traced_bytes) if r.peak_traced_bytes else "-"
        rows.append((str(r.n), r.mode, r.algorithm, str(r.trial), str(r.scramble_length),
                     str(r.solution_length), f"{r.solve_time_s:.3f}", mem,
                     "sí" if r.validated else "no", r.status + (f" ({r.error})" if r.error else "")))
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]) - 1)]
    out = []
    for row in rows:
        out.append("  ".join(c.ljust(w) for c, w in zip(row[:-1], widths)) + "  " + row[-1])
    return "\n".join(out)


def summarize(records: Iterable[BenchmarkRecord]) -> List[dict]:
    """Medias por (N, modo, algoritmo)."""
    groups = {}
    for r in records:
        groups.setdefault((r.n, r.mode, r.algorithm), []).append(r)
    out = []
    for (n, mode, alg), rs in sorted(groups.items()):
        ok = [r for r in rs if r.status == "ok"]
        out.append({
            "n": n, "mode": mode, "algorithm": alg, "trials": len(rs), "ok": len(ok),
            "mean_solution_length": (sum(r.solution_length for r in ok) / len(ok)) if ok else None,
            "mean_solve_time_s": (sum(r.solve_time_s for r in ok) / len(ok)) if ok else None,
            "max_peak_traced_bytes": max((r.peak_traced_bytes or 0) for r in rs),
        })
    return out
