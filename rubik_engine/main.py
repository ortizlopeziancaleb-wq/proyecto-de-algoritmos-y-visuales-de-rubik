"""Línea de comandos y demostraciones.

Uso: ``python -m rubik_engine <comando> [opciones]`` (o ``python main.py``).

Comandos: ``demo``, ``solve``, ``real``, ``reference``, ``scramble``,
``apply``, ``validate``, ``show``, ``estimate``, ``solvers``, ``benchmark``,
``serve`` (protocolo JSON por líneas en stdin/stdout).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .api import RubikEngine, estimate_resources
from .benchmark import BenchmarkConfig, format_table, records_to_csv, records_to_json, run_benchmark, summarize
from .cube_moves import apply_moves, format_moves
from .cube_scrambler import Scrambler
from .cube_state import CubeState
from .cube_validator import validate_state
from .evaluation import run_real_mode, run_reference_mode, solve_state
from .resources import describe_bytes
from .solver_interface import get_solver, solver_infos


def _print(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, ensure_ascii=False, indent=2, default=str))
    else:
        if isinstance(obj, dict):
            for k, v in obj.items():
                print(f"{k}: {v}")
        else:
            print(obj)


def _load_state(args) -> CubeState:
    if getattr(args, "state", None):
        return CubeState.from_facelets(args.n, args.state)
    st = CubeState(args.n)
    if getattr(args, "moves", None):
        apply_moves(st, args.moves)
    return st


def cmd_demo(args) -> int:
    print("=== Demostración del motor rubik_engine ===\n")
    for n in args.sizes:
        print(f"--- Cubo {n}x{n}x{n} ---")
        ref = run_reference_mode(n, seed=args.seed)
        print(f"Modo de referencia (validación del motor): mezcla de {ref.scramble_length} giros, "
              f"estado original recuperado = {ref.recovered_original}  [no es una resolución]")
        rep = run_real_mode(n, get_solver(args.solver), seed=args.seed, time_limit_s=args.time_limit)
        if rep.status == "solved":
            print(f"Modo real ({rep.solver}): resuelto y verificado con {rep.solution_length} giros "
                  f"en {rep.solve_time_s:.3f} s")
        else:
            print(f"Modo real ({rep.solver}): {rep.status} — {rep.error}")
        for s in rep.stages:
            if isinstance(s, dict):
                print(f"    etapa {s['name']}: {s['moves']} giros, {s['duration_s']:.3f} s {s['notes']}")
        print()
    return 0


def cmd_solve(args) -> int:
    if args.random:
        st = CubeState(args.n)
        sc = Scrambler(args.seed).generate(args.n, args.length, args.kind)
        apply_moves(st, sc.moves)
        if not args.json:
            print(f"Mezcla aleatoria (semilla {sc.seed}, oculta al solucionador): {len(sc)} giros")
    else:
        st = _load_state(args)
    rep = validate_state(st)
    if not rep.valid:
        _print({"valid": False, "errors": rep.errors}, args.json)
        return 2
    if args.show and not args.json:
        print(st.to_net())
    result = solve_state(st, get_solver(args.solver), args.time_limit)
    out = result.to_dict()
    if args.json:
        _print(out, True)
    else:
        print(f"Solucionador: {result.solver}")
        print(f"Verificado: {result.verified}")
        print(f"Giros: {result.move_count}   Tiempo: {result.duration_s:.3f} s")
        for s in result.stages:
            print(f"  - {s.name}: {s.moves} giros, {s.duration_s:.3f} s {s.notes}")
        if result.move_count <= args.max_print:
            print("Solución:", format_moves(result.moves))
        else:
            print(f"Solución de {result.move_count} giros (use --json o --max-print para verla)")
    return 0 if result.verified else 1


def cmd_real(args) -> int:
    rep = run_real_mode(args.n, get_solver(args.solver), args.length, args.seed, args.kind,
                        time_limit_s=args.time_limit, include_solution=args.include_solution)
    _print(rep.to_dict(), args.json)
    return 0 if rep.solved else 1


def cmd_reference(args) -> int:
    rep = run_reference_mode(args.n, args.length, args.seed, args.kind)
    _print(rep.to_dict(), args.json)
    return 0 if rep.recovered_original else 1


def cmd_scramble(args) -> int:
    sc = Scrambler(args.seed).generate(args.n, args.length, args.kind)
    if args.json:
        st = CubeState(args.n)
        apply_moves(st, sc.moves)
        _print({**sc.to_dict(), "state": st.to_facelets()}, True)
    else:
        print(f"semilla={sc.seed} longitud={len(sc)}")
        print(sc)
    return 0


def cmd_apply(args) -> int:
    st = CubeState.from_facelets(args.n, args.state) if args.state else CubeState(args.n)
    parsed = apply_moves(st, args.moves)
    if args.json:
        _print({"n": args.n, "applied": len(parsed), "solved": st.is_solved(), "state": st.to_facelets()}, True)
    else:
        print(st.to_net() if args.n <= 12 else st.to_facelets())
        print(f"giros aplicados: {len(parsed)}  resuelto: {st.is_solved()}")
    return 0


def cmd_validate(args) -> int:
    rep = validate_state(_load_state(args))
    _print(rep.to_dict(), args.json)
    return 0 if rep.valid else 2


def cmd_show(args) -> int:
    print(_load_state(args).to_net())
    return 0


def cmd_estimate(args) -> int:
    _print(estimate_resources(args.n), args.json)
    return 0


def cmd_solvers(args) -> int:
    infos = solver_infos()
    if args.json:
        _print(infos, True)
    else:
        for i in infos:
            rng = f"N>={i['min_n']}" + (f", N<={i['max_n']}" if i["max_n"] else "")
            print(f"{i['name']} ({rng}{', óptimo' if i['optimal'] else ''})")
            print(f"    {i['description']}")
            print(f"    Limitaciones: {i['limitations']}")
    return 0


def cmd_benchmark(args) -> int:
    cfg = BenchmarkConfig(sizes=args.sizes, trials=args.trials, modes=args.modes, solver=args.solver,
                          seed=args.seed, scramble_length=args.length, scramble_kind=args.kind,
                          timeout_s=args.timeout,
                          memory_limit_bytes=int(args.memory_limit_mb * 2**20) if args.memory_limit_mb else None,
                          isolate=not args.no_isolate)

    def progress(r):
        if not args.json:
            print(f"  N={r.n} {r.mode} #{r.trial}: {r.status} ({r.solve_time_s:.3f} s, "
                  f"{r.solution_length} giros)", flush=True)

    records = run_benchmark(cfg, on_record=progress)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(records_to_json(records))
    if args.csv:
        with open(args.csv, "w", encoding="utf-8", newline="") as fh:
            fh.write(records_to_csv(records))
    if args.json:
        print(records_to_json(records))
    else:
        print()
        print(format_table(records))
        print()
        for s in summarize(records):
            mem = describe_bytes(s["max_peak_traced_bytes"])
            print(f"N={s['n']} {s['mode']} {s['algorithm']}: {s['ok']}/{s['trials']} correctas, "
                  f"longitud media={s['mean_solution_length']}, tiempo medio={s['mean_solve_time_s']}, "
                  f"memoria máx.={mem}")
    return 0 if all(r.status == "ok" for r in records) else 1


def cmd_serve(args) -> int:
    """Protocolo JSON por líneas: una petición por línea en stdin, una respuesta por línea en stdout."""
    engine = RubikEngine(expose_scramble=args.expose_scramble)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"ok": False, "error": {"type": "JSONDecodeError", "message": str(exc)}}
        else:
            if isinstance(req, dict) and req.get("cmd") == "quit":
                print(json.dumps({"ok": True, "result": "bye", "id": req.get("id")}), flush=True)
                break
            resp = engine.handle(req)
        print(json.dumps(resp, ensure_ascii=False, default=str), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rubik_engine", description="Motor de resolución de cubos Rubik N×N×N")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, n_required=True):
        sp.add_argument("--n", type=int, required=n_required, default=3, help="lado del cubo")
        sp.add_argument("--json", action="store_true", help="salida JSON")

    def scramble_opts(sp):
        sp.add_argument("--seed", type=int, default=None)
        sp.add_argument("--length", type=int, default=None)
        sp.add_argument("--kind", default="wca", choices=["wca", "outer", "layers"])

    sp = sub.add_parser("demo", help="demostración en varios tamaños")
    sp.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 5])
    sp.add_argument("--seed", type=int, default=2024)
    sp.add_argument("--solver", default="reference")
    sp.add_argument("--time-limit", type=float, default=None)
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("solve", help="resolver un estado (modo real)")
    common(sp)
    scramble_opts(sp)
    sp.add_argument("--state", help="cadena de 6·N² letras URFDLB")
    sp.add_argument("--moves", help="partir del cubo resuelto y aplicar estos giros")
    sp.add_argument("--random", action="store_true", help="mezcla aleatoria (oculta al solucionador)")
    sp.add_argument("--solver", default="reference")
    sp.add_argument("--time-limit", type=float, default=None)
    sp.add_argument("--show", action="store_true")
    sp.add_argument("--max-print", type=int, default=400)
    sp.set_defaults(func=cmd_solve)

    sp = sub.add_parser("real", help="evaluación en modo real con mezcla aleatoria")
    common(sp)
    scramble_opts(sp)
    sp.add_argument("--solver", default="reference")
    sp.add_argument("--time-limit", type=float, default=None)
    sp.add_argument("--include-solution", action="store_true")
    sp.set_defaults(func=cmd_real)

    sp = sub.add_parser("reference", help="modo de referencia (valida el motor)")
    common(sp)
    scramble_opts(sp)
    sp.set_defaults(func=cmd_reference)

    sp = sub.add_parser("scramble", help="generar una mezcla")
    common(sp)
    scramble_opts(sp)
    sp.set_defaults(func=cmd_scramble)

    sp = sub.add_parser("apply", help="aplicar giros")
    common(sp)
    sp.add_argument("--moves", required=True)
    sp.add_argument("--state")
    sp.set_defaults(func=cmd_apply)

    sp = sub.add_parser("validate", help="validar un estado")
    common(sp)
    sp.add_argument("--state")
    sp.add_argument("--moves")
    sp.set_defaults(func=cmd_validate)

    sp = sub.add_parser("show", help="mostrar la red desplegada")
    common(sp)
    sp.add_argument("--state")
    sp.add_argument("--moves")
    sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("estimate", help="estimar memoria para un tamaño")
    common(sp)
    sp.set_defaults(func=cmd_estimate)

    sp = sub.add_parser("solvers", help="listar solucionadores y limitaciones")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_solvers)

    sp = sub.add_parser("benchmark", help="medir rendimiento")
    sp.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 5])
    sp.add_argument("--trials", type=int, default=3)
    sp.add_argument("--modes", nargs="+", default=["real"], choices=["real", "reference"])
    sp.add_argument("--solver", default="reference")
    sp.add_argument("--seed", type=int, default=12345)
    sp.add_argument("--length", type=int, default=None)
    sp.add_argument("--kind", default="wca", choices=["wca", "outer", "layers"])
    sp.add_argument("--timeout", type=float, default=120.0, help="tiempo límite por prueba (s)")
    sp.add_argument("--memory-limit-mb", type=float, default=None)
    sp.add_argument("--no-isolate", action="store_true", help="no usar subprocesos")
    sp.add_argument("--out", help="guardar JSON")
    sp.add_argument("--csv", help="guardar CSV")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_benchmark)

    sp = sub.add_parser("serve", help="protocolo JSON por líneas en stdin/stdout")
    sp.add_argument("--expose-scramble", action="store_true",
                    help="incluir la mezcla en las respuestas de 'scramble' (por defecto oculta)")
    sp.set_defaults(func=cmd_serve)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except KeyboardInterrupt:  # pragma: no cover
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
