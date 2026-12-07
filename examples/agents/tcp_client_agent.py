#!/usr/bin/env python3
"""Cliente TCP de ejemplo: se conecta al laboratorio (modalidad TCP) en
127.0.0.1 y juega movimientos aleatorios. Mismo protocolo JSON por líneas.

1. En el laboratorio, elija "Agente externo: conexión TCP local" y pulse Iniciar
   (o ``python -m rubik_lab run -p tcp:8765``).
2. Ejecute: ``python examples/agents/tcp_client_agent.py --port 8765``
"""

import argparse
import json
import random
import socket
import sys
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--token", default=None)
    ap.add_argument("--budget", type=int, default=100)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    deadline = time.monotonic() + 15  # el laboratorio puede tardar en empezar a escuchar
    while True:
        try:
            sock = socket.create_connection(("127.0.0.1", args.port), timeout=30)
            break
        except ConnectionRefusedError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.2)
    rfile = sock.makefile("r", encoding="utf-8")

    def call(cmd, **fields):
        fields["cmd"] = cmd
        sock.sendall((json.dumps(fields) + "\n").encode("utf-8"))
        line = rfile.readline()
        if not line:
            sys.exit(0)
        return json.loads(line)

    hello = call("hello", token=args.token) if args.token else call("hello")
    if not hello["ok"]:
        print(f"rechazado: {hello['error']}", file=sys.stderr)
        return 1
    moves = call("legal_moves", enumerate=True, include_wide=False)["result"]["moves"]
    for _ in range(args.budget):
        resp = call("apply_move", move=rng.choice(moves))
        if resp["ok"] and resp["result"]["solved"]:
            break
        if not resp["ok"] and resp["error"]["type"] == "TrialStopped":
            break
    print(json.dumps(call("stats")["result"]), file=sys.stderr)
    call("done")
    sock.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
