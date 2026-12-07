"""Interfaz de línea de comandos del laboratorio (sin interfaz gráfica).

Ejemplos::

    python -m rubik_lab gui
    python -m rubik_lab plan 1000
    python -m rubik_lab run -n 3 --seed 7 --participant solver:reference
    python -m rubik_lab run -n 4 --participant "subprocess:python examples/agents/random_agent.py"
    python -m rubik_lab compare -n 3 --seed 1 -p solver:reference -p agent:random:200 -p reference
    python -m rubik_lab results --compare
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .core.metrics import human_bytes
from .core.results import ResultsStore, compare
from .lab import Laboratory, ResourceRiskError, make_participant
from .rubik.generator import ScrambleConfig

SUMMARY_FIELDS = ["participant_name", "mode", "n", "status", "verified", "moves", "invalid_moves",
                  "active_time_s", "moves_per_second", "compute_time_s", "is_solver_result"]


def _fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:.4g}"
    return "-" if v is None else str(v)


def _table(rows: List[dict], cols: List[str]) -> str:
    data = [[_fmt(r.get(c)) for c in cols] for r in rows]
    widths = [max([len(c)] + [len(row[i]) for row in data]) for i, c in enumerate(cols)]
    lines = ["  ".join(c.ljust(w) for c, w in zip(cols, widths)),
             "  ".join("-" * w for w in widths)]
    lines += ["  ".join(v.ljust(w) for v, w in zip(row, widths)) for row in data]
    return "\n".join(lines)


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("-n", type=int, default=3, help="dimensión del cubo (N)")
    p.add_argument("--length", type=int, default=None, help="longitud de la mezcla (por defecto recomendada)")
    p.add_argument("--seed", type=int, default=None, help="semilla de la mezcla (reproducible)")
    p.add_argument("--kind", default="wca", choices=["wca", "outer", "layers"])
    p.add_argument("--time-limit", type=float, default=None, help="segundos por prueba")
    p.add_argument("--max-moves", type=int, default=None)
    p.add_argument("--accept-risk", action="store_true", help="crear el cubo aunque el plan avise de riesgo")
    p.add_argument("--json", action="store_true", help="salida JSON")
    p.add_argument("--quiet", action="store_true", help="no mostrar el registro de la prueba")
    p.add_argument("--results", default=None, help="archivo JSONL de resultados")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rubik_lab", description="Laboratorio de cubos Rubik e IA")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("gui", help="abrir la interfaz gráfica")
    p = sub.add_parser("plan", help="estimar memoria y riesgo de crear un cubo")
    p.add_argument("n", type=int)
    p = sub.add_parser("run", help="ejecutar una prueba")
    _add_common(p)
    p.add_argument("-p", "--participant", default="solver:reference",
                   help="solver:<nombre> | reference | agent:random[:presupuesto] | subprocess:<cmd> | tcp[:puerto]")
    p = sub.add_parser("compare", help="comparar participantes en condiciones idénticas")
    _add_common(p)
    p.add_argument("-p", "--participant", action="append", required=True)
    p = sub.add_parser("results", help="mostrar resultados guardados")
    p.add_argument("--results", default=None)
    p.add_argument("--compare", action="store_true", help="agrupar por condición y participante")
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--json", action="store_true")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "gui":
        from .gui.app import main as gui_main

        return gui_main([sys.argv[0]])
    if args.cmd == "plan":
        plan = Laboratory().plan(args.n)
        info = dict(plan.to_dict(), allowed=plan.allowed)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0 if plan.allowed else 1
    store = ResultsStore(args.results) if args.results else ResultsStore()
    if args.cmd == "results":
        records = store.load(limit=args.limit)
        rows = compare(records) if args.compare else records
        if args.json:
            print(json.dumps(rows, ensure_ascii=False, indent=2, default=str))
        elif args.compare:
            print(_table(rows, ["condition_key", "participant_name", "mode", "trials", "solved", "success_rate",
                                "mean_moves", "mean_time_s"]))
        else:
            print(_table(rows, ["trial_id"] + SUMMARY_FIELDS))
        return 0

    lab = Laboratory(store)
    log = None if (args.quiet or args.json) else (lambda m: print(m, file=sys.stderr))
    cfg = ScrambleConfig(args.length, args.seed, args.kind)
    try:
        if args.cmd == "run":
            participant = make_participant(args.participant, seed=args.seed)
            env = lab.create_cube(args.n, accept_risk=args.accept_risk)
            rec = lab.scramble(cfg)
            if log:
                log(f"Cubo {env.n}×{env.n}×{env.n} ({human_bytes(env.state_bytes)}); mezcla de "
                    f"{rec['length']} giros, semilla {rec['seed']}")
            records = [lab.run_trial(participant, args.time_limit, args.max_moves, log)]
        else:
            if not args.accept_risk and not lab.plan(args.n).allowed:
                raise ResourceRiskError(lab.plan(args.n))
            participants = [make_participant(s, seed=args.seed) for s in args.participant]
            records = lab.compare(participants, args.n, cfg, args.time_limit, args.max_moves, log)
    except ResourceRiskError as exc:
        print(f"Riesgo de recursos: {exc}\nUse --accept-risk para continuar.", file=sys.stderr)
        return 3
    except (ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(records, ensure_ascii=False, indent=2, default=str))
    else:
        print(_table(records, SUMMARY_FIELDS))
        if args.cmd == "compare":
            print()
            print(_table(compare(records), ["participant_name", "mode", "trials", "solved", "success_rate",
                                            "mean_moves", "mean_time_s"]))
    if args.cmd == "compare":  # que un participante no resuelva no es un error de la CLI
        return 1 if any(r.get("status") == "error" for r in records) else 0
    ok = all(r.get("status") in ("solved", "engine_ok") for r in records)
    return 0 if ok else 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
