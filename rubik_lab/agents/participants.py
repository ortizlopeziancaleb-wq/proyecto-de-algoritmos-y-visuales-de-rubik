"""Agentes participantes.

* :class:`RandomAgent` — línea base: movimientos legales aleatorios.
* :class:`PolicyAgent` — agente Python con una política ``f(estado, legales) -> movimientos``.
* :class:`SubprocessAgent` — programa externo (cualquier lenguaje) que habla el
  protocolo JSON por líneas: escribe peticiones en su stdout y lee respuestas
  en su stdin.
* :class:`TcpAgent` — agente externo que se conecta por TCP a ``127.0.0.1``.

Ninguno recibe la mezcla ni la solución: solo la pasarela.
"""

from __future__ import annotations

import json
import os
import random
import shlex
import socket
import subprocess
import threading
import time
from typing import Callable, List, Optional, Sequence, Union

from ..core.control import TrialStopped
from ..core.participant import Participant, ParticipantContext


class RandomAgent(Participant):
    """Aplica giros exteriores aleatorios hasta resolver o agotar ``budget``."""

    kind = "agent"

    def __init__(self, seed: Optional[int] = None, budget: int = 1000, batch: int = 1):
        super().__init__("random-agent")
        self.seed = seed
        self.budget = budget
        self.batch = max(1, batch)

    def run(self, gateway, context: ParticipantContext) -> None:
        rng = random.Random(self.seed)
        legal = gateway.legal_moves()["outer"]
        done = 0
        while done < self.budget:
            if gateway.is_solved():
                break
            k = min(self.batch, self.budget - done)
            gateway.apply_moves([rng.choice(legal) for _ in range(k)])
            done += k
        gateway.declare_done()


class PolicyAgent(Participant):
    """Agente definido por una función ``policy(observation, legal) -> movimientos``.

    La política devuelve una cadena o lista de movimientos (o ``None`` para
    terminar). Útil para conectar modelos de IA locales desde Python.
    """

    kind = "agent"

    def __init__(self, name: str, policy: Callable, max_steps: int = 10_000):
        super().__init__(name)
        self.policy = policy
        self.max_steps = max_steps

    def run(self, gateway, context: ParticipantContext) -> None:
        legal = gateway.legal_moves()
        for _ in range(self.max_steps):
            if gateway.is_solved():
                break
            action = self.policy(gateway.get_state("facelets"), legal)
            if not action:
                break
            gateway.apply_moves(action)
        gateway.declare_done()


def _serve_stream(gateway, read_line: Callable[[], Optional[str]], write_line: Callable[[str], None],
                  context: ParticipantContext, idle_timeout_s: Optional[float]) -> None:
    """Bucle común: lee peticiones JSON, responde con la pasarela."""
    while True:
        if context.control.stopped:
            raise TrialStopped(context.control.stop_reason or "detenida")
        line = read_line()
        if line is None:  # fin de la conexión / proceso terminado
            return
        line = line.strip()
        if not line:
            continue
        req = None
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"ok": False, "error": {"type": "JSONDecodeError", "message": str(exc)}}
        else:
            resp = gateway.handle(req)
        write_line(json.dumps(resp, ensure_ascii=False, default=str))
        if isinstance(req, dict) and req.get("cmd") == "done":
            return
        if resp.get("error", {}).get("type") == "TrialStopped":
            return


def _program_label(command: Sequence[str]) -> str:
    """Nombre legible: el script si el programa es un intérprete (``python x.py``)."""
    base = [os.path.basename(c) for c in command]
    if len(base) > 1 and base[0].lower().startswith(("python", "node", "ruby", "perl", "java")):
        rest = [b for b in base[1:] if not b.startswith("-")]
        if rest:
            return rest[0]
    return base[0] if base else "?"


class SubprocessAgent(Participant):
    """Lanza un programa externo y le da acceso a la pasarela por stdin/stdout."""

    kind = "agent"

    def __init__(self, command: Union[str, Sequence[str]], name: Optional[str] = None,
                 cwd: Optional[str] = None, startup_timeout_s: float = 30.0):
        self.command: List[str] = shlex.split(command) if isinstance(command, str) else list(command)
        super().__init__(name or f"subprocess:{_program_label(self.command)}")
        self.cwd = cwd
        self.startup_timeout_s = startup_timeout_s
        self.stderr_tail: List[str] = []
        self.returncode: Optional[int] = None

    def run(self, gateway, context: ParticipantContext) -> None:
        context.emit(f"Lanzando agente externo: {' '.join(self.command)}")
        proc = subprocess.Popen(self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1, cwd=self.cwd)

        def drain_stderr():
            for line in proc.stderr:  # type: ignore[union-attr]
                self.stderr_tail.append(line.rstrip())
                del self.stderr_tail[:-50]
                context.emit(f"[agente] {line.rstrip()}")

        threading.Thread(target=drain_stderr, daemon=True).start()

        def watchdog():
            # Termina el proceso si se detiene la prueba; acaba solo si el proceso termina.
            while proc.poll() is None:
                if context.control.stop_event.wait(0.2):
                    if proc.poll() is None:
                        proc.kill()
                    return

        threading.Thread(target=watchdog, daemon=True).start()

        def read_line():
            line = proc.stdout.readline()  # type: ignore[union-attr]
            return line if line else None

        def write_line(s: str):
            try:
                proc.stdin.write(s + "\n")  # type: ignore[union-attr]
                proc.stdin.flush()  # type: ignore[union-attr]
            except (BrokenPipeError, OSError):
                pass

        try:
            _serve_stream(gateway, read_line, write_line, context, None)
        finally:
            try:
                proc.stdin.close()  # type: ignore[union-attr]
            except OSError:
                pass
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            self.returncode = proc.returncode
            context.emit(f"Agente externo terminado (código {proc.returncode}).")


class TcpAgent(Participant):
    """Espera a que un agente externo se conecte a ``127.0.0.1:port``.

    Solo escucha en la interfaz local. Opcionalmente exige un ``token`` en el
    primer mensaje (``{"cmd": "hello", "token": "..."}``).
    """

    kind = "agent"

    def __init__(self, port: int = 0, token: Optional[str] = None, accept_timeout_s: float = 300.0,
                 name: str = "tcp-agent"):
        super().__init__(name)
        self.port = port
        self.token = token
        self.accept_timeout_s = accept_timeout_s
        self.bound_port: Optional[int] = None
        self.ready = threading.Event()

    def run(self, gateway, context: ParticipantContext) -> None:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", self.port))
        srv.listen(1)
        srv.settimeout(0.25)
        self.bound_port = srv.getsockname()[1]
        self.ready.set()
        context.emit(f"Esperando agente TCP en 127.0.0.1:{self.bound_port}…")
        deadline = time.monotonic() + self.accept_timeout_s
        conn = None
        try:
            while conn is None:
                if context.control.stopped:
                    raise TrialStopped(context.control.stop_reason or "detenida")
                if time.monotonic() > deadline:
                    raise TimeoutError("ningún agente se conectó a tiempo")
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
        finally:
            srv.close()
        context.emit("Agente TCP conectado.")
        conn.settimeout(0.25)
        authed = self.token is None
        buf = bytearray()
        max_line = 64 * 1024 * 1024

        def read_line():
            # Lectura manual por líneas: ``socket.makefile`` queda inutilizable
            # tras el primer ``socket.timeout`` y aquí el timeout es el sondeo
            # que permite atender a la orden de detener.
            while True:
                nl = buf.find(b"\n")
                if nl >= 0:
                    line = bytes(buf[:nl + 1])
                    del buf[:nl + 1]
                    return line.decode("utf-8", errors="replace")
                if context.control.stopped:
                    return None
                if len(buf) > max_line:
                    return None
                try:
                    chunk = conn.recv(65536)
                except socket.timeout:
                    continue
                except OSError:
                    return None
                if not chunk:
                    if buf:
                        line = bytes(buf)
                        buf.clear()
                        return line.decode("utf-8", errors="replace")
                    return None
                buf.extend(chunk)

        def write_line(s: str):
            try:
                conn.sendall((s + "\n").encode("utf-8"))
            except OSError:
                pass

        def guarded_read():
            nonlocal authed
            line = read_line()
            if line is None or authed:
                return line
            try:
                req = json.loads(line)
            except json.JSONDecodeError:
                req = {}
            if req.get("token") == self.token:
                authed = True
                return line
            write_line(json.dumps({"ok": False, "error": {"type": "Unauthorized", "message": "token no válido"}}))
            return None

        try:
            _serve_stream(gateway, guarded_read, write_line, context, None)
        finally:
            try:
                conn.close()
            except OSError:
                pass
