"""Registro persistente de resultados (JSON Lines) y comparación.

Cada prueba terminada se añade como una línea JSON. Las comparaciones agrupan
por *condición* (``condition_key``: entorno, dimensión, semilla, longitud y
tipo de mezcla, límites), de modo que solo se comparan participantes que se
enfrentaron exactamente al mismo estado inicial y a las mismas reglas.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def default_results_path() -> Path:
    env = os.environ.get("RUBIK_LAB_RESULTS")
    if env:
        return Path(env)
    return Path.home() / ".local" / "share" / "rubik_lab" / "results.jsonl"


def make_condition_key(environment: str, n: int, seed, length: int, kind: str,
                       time_limit_s=None, max_moves=None) -> str:
    return f"{environment}|n={n}|seed={seed}|len={length}|kind={kind}|t={time_limit_s}|max={max_moves}"


class ResultsStore:
    def __init__(self, path: Optional[os.PathLike] = None):
        self.path = Path(path) if path is not None else default_results_path()
        self._lock = threading.Lock()

    def append(self, record: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(record, ensure_ascii=False, default=str)
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")

    def load(self, limit: Optional[int] = None) -> List[dict]:
        if not self.path.exists():
            return []
        out: List[dict] = []
        with self._lock, open(self.path, "r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # línea dañada: se ignora
        if limit is not None:
            out = out[-limit:]
        return out

    def clear(self) -> None:
        with self._lock:
            if self.path.exists():
                self.path.unlink()

    def filter(self, records: Optional[Iterable[dict]] = None, **criteria) -> List[dict]:
        records = self.load() if records is None else list(records)
        return [r for r in records if all(r.get(k) == v for k, v in criteria.items())]


def compare(records: Iterable[dict]) -> List[dict]:
    """Agrupa por condición y participante y calcula medias comparables."""
    groups: Dict[tuple, List[dict]] = {}
    for r in records:
        key = (r.get("condition_key", ""), r.get("participant_name", ""), r.get("mode", ""))
        groups.setdefault(key, []).append(r)
    rows = []
    for (cond, name, mode), rs in sorted(groups.items()):
        solved = [r for r in rs if r.get("status") == "solved" and r.get("verified")]
        n = len(rs)

        def mean(field, items=solved):
            vals = [float(r.get(field) or 0) for r in items]
            return sum(vals) / len(vals) if vals else None

        rows.append({
            "condition_key": cond,
            "participant_name": name,
            "mode": mode,
            "n": rs[0].get("n"),
            "trials": n,
            "solved": len(solved),
            "success_rate": len(solved) / n if n else 0.0,
            "mean_moves": mean("moves"),
            "mean_time_s": mean("active_time_s"),
            "mean_moves_per_second": mean("moves_per_second", rs),
            "total_invalid_moves": sum(int(r.get("invalid_moves") or 0) for r in rs),
        })
    return rows
