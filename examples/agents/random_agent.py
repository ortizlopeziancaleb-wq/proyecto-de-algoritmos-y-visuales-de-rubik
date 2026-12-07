#!/usr/bin/env python3
"""Agente externo de ejemplo: movimientos aleatorios (línea base).

Protocolo (ver docs/LAB_PROTOCOL.md): el agente ESCRIBE peticiones JSON en su
salida estándar, una por línea, y LEE las respuestas por su entrada estándar.
Los mensajes de diagnóstico van a stderr (el laboratorio los muestra en el
registro). Solo usa la biblioteca estándar: puede servir de plantilla para
agentes en cualquier lenguaje.

Uso desde el laboratorio:
    python -m rubik_lab run -n 3 -p "subprocess:python examples/agents/random_agent.py --budget 200"
"""

import argparse
import json
import random
import sys


def call(cmd, **fields):
    fields["cmd"] = cmd
    sys.stdout.write(json.dumps(fields) + "\n")
    sys.stdout.flush()
    line = sys.stdin.readline()
    if not line:
        sys.exit(0)  # el laboratorio cerró la conexión (prueba detenida)
    return json.loads(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=200)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    hello = call("hello")
    n = hello["result"]["n"]
    print(f"conectado: protocolo {hello['result']['protocol']} v{hello['result']['version']}, N={n}",
          file=sys.stderr)
    moves = call("legal_moves", enumerate=True, include_wide=False)["result"]["moves"]
    for i in range(args.budget):
        resp = call("apply_move", move=rng.choice(moves))
        if not resp["ok"]:
            if resp["error"]["type"] == "TrialStopped":
                break
            continue
        if resp["result"]["solved"]:
            print(f"resuelto tras {i + 1} movimientos", file=sys.stderr)
            break
    call("done")


if __name__ == "__main__":
    main()
