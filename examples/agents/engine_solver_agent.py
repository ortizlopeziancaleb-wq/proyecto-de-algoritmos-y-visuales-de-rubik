#!/usr/bin/env python3
"""Agente externo que usa el motor ``rubik_engine`` como si fuera una IA.

Demuestra que un programa independiente puede resolver el cubo usando solo el
protocolo: pide el estado (no recibe la mezcla), calcula con el motor y envía
los movimientos. El laboratorio comprueba el resultado por su cuenta.

Uso:
    python -m rubik_lab run -n 4 -p "subprocess:python examples/agents/engine_solver_agent.py"
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

from rubik_engine import CubeState, get_solver, run_solver  # noqa: E402


def call(cmd, **fields):
    fields["cmd"] = cmd
    sys.stdout.write(json.dumps(fields) + "\n")
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)
    return json.loads(line)


def main():
    n = call("dimensions")["result"]["n"]
    facelets = call("get_state", format="facelets")["result"]["state"]
    state = CubeState.from_facelets(n, facelets)
    result = run_solver(get_solver("reference"), state)
    print(f"solución calculada: {result.move_count} movimientos", file=sys.stderr)
    moves = [str(m) for m in result.moves]
    for i in range(0, len(moves), 500):  # lotes: el laboratorio puede limitar su tamaño
        resp = call("apply_moves", moves=moves[i:i + 500])
        if not resp["ok"]:
            print(f"error: {resp['error']}", file=sys.stderr)
            break
    print(f"resuelto según el laboratorio: {call('is_solved')['result']['solved']}", file=sys.stderr)
    call("done")


if __name__ == "__main__":
    main()
