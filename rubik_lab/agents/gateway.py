"""Pasarela controlada entre un participante (IA, solucionador) y el entorno.

Es el **único** punto de acceso de los participantes al cubo:

* expone dimensiones, estado, movimientos legales, aplicar movimiento(s),
  ¿está resuelto? y estadísticas;
* **nunca** expone la mezcla, su semilla ni una solución;
* aplica el control de ejecución (pausa, paso a paso, detener), los límites
  de movimientos y tiempo, el ritmo de animación y cuenta movimientos
  inválidos;
* toda comprobación de "resuelto" la hace el propio laboratorio.

:meth:`AgentGateway.handle` implementa el protocolo JSON documentado en
``docs/LAB_PROTOCOL.md``.
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from ..core.control import ExecutionControl, RunState, TrialStopped
from ..core.environment import Environment, StepResult
from ..core.metrics import TrialMetrics

PROTOCOL_NAME = "rubik-lab-agent"
PROTOCOL_VERSION = 1


class LimitReached(TrialStopped):
    pass


class AgentGateway:
    def __init__(self, env: Environment, control: Optional[ExecutionControl] = None,
                 metrics: Optional[TrialMetrics] = None, max_moves: Optional[int] = None,
                 time_limit_s: Optional[float] = None, move_delay_s: float = 0.0,
                 max_batch: int = 1_000_000):
        self.env = env
        self.control = control or ExecutionControl()
        self.metrics = metrics or TrialMetrics()
        self.max_moves = max_moves
        self.time_limit_s = time_limit_s
        self.move_delay_s = move_delay_s  # ritmo para animaciones (0 = máxima velocidad)
        self.max_batch = max_batch
        self.finished_by_agent = False
        self._t0 = time.monotonic()

    # ------------------------------------------------------------ límites
    def _check_limits(self, incoming: int = 0) -> None:
        if self.time_limit_s is not None:
            active = time.monotonic() - self._t0 - self.control.paused_time()
            if active > self.time_limit_s:
                self.control.stop("límite de tiempo")
                raise LimitReached(f"límite de tiempo de {self.time_limit_s} s alcanzado")
        if self.max_moves is not None and self.metrics.moves + incoming > self.max_moves:
            self.control.stop("límite de movimientos")
            raise LimitReached(f"límite de {self.max_moves} movimientos alcanzado")

    # --------------------------------------------------------- consultas
    def dimensions(self) -> Dict[str, Any]:
        self.metrics.requests += 1
        return self.env.describe()

    def get_state(self, fmt: str = "facelets") -> Any:
        self.metrics.requests += 1
        return self.env.observe(fmt)

    def legal_moves(self, enumerate_all: bool = False, include_wide: bool = True, limit: int = 100_000):
        self.metrics.requests += 1
        return self.env.legal_actions(enumerate_all, include_wide=include_wide, limit=limit) \
            if hasattr(self.env, "n") else self.env.legal_actions(enumerate_all)

    def is_solved(self) -> bool:
        self.metrics.requests += 1
        return self.env.is_solved()

    def stats(self) -> Dict[str, Any]:
        self.metrics.requests += 1
        s = self.metrics.snapshot()
        allowed = ("moves", "invalid_moves", "requests", "elapsed_s", "active_time_s", "moves_per_second",
                   "status", "n", "participant_name")
        out = {k: s.get(k) for k in allowed}
        out["max_moves"] = self.max_moves
        out["time_limit_s"] = self.time_limit_s
        return out

    # ----------------------------------------------------------- acciones
    def apply_move(self, move: str) -> StepResult:
        return self.apply_moves([move])

    def apply_moves(self, moves: Any, chunk: Optional[int] = None) -> StepResult:
        """Aplica movimientos respetando pausa/paso a paso y límites.

        Con ``move_delay_s > 0`` o en modo paso a paso se aplican de uno en uno
        (para poder verlos); si no, en bloques atómicos.
        """
        self.metrics.requests += 1
        if isinstance(moves, str):
            tokens = moves.replace(",", " ").split()
        else:
            tokens = [str(m) for m in moves]
        if len(tokens) > self.max_batch:
            self.metrics.add_invalid(1)
            return StepResult(0, 1, f"lote de {len(tokens)} movimientos; máximo {self.max_batch}",
                              self.env.is_solved())
        total = StepResult(0, solved=self.env.is_solved())
        if not tokens:
            return total
        # Validación previa de todo el lote: si algo es inválido no se aplica nada.
        check = getattr(self.env, "validate_actions", None)
        if check is not None:
            err = check(tokens)
            if err:
                self.metrics.add_invalid(1)
                return StepResult(0, 1, err, self.env.is_solved())
        big = chunk or 4096
        i = 0
        while i < len(tokens):
            # De uno en uno si hay ritmo de animación o la prueba está en pausa
            # (modo paso a paso: cada «paso» es exactamente un movimiento).
            one_by_one = self.move_delay_s > 0 or big == 1 or self.control.state == RunState.PAUSED
            self.control.checkpoint()
            if self.control.state == RunState.PAUSED:
                one_by_one = True
            part = tokens[i:i + (1 if one_by_one else big)]
            self._check_limits(len(part))
            res = self.env.step(part)
            if res.invalid:
                self.metrics.add_invalid(res.invalid)
                total.invalid += res.invalid
                total.error = res.error
                total.solved = res.solved
                return total
            self.metrics.add_moves(res.applied)
            total.applied += res.applied
            total.solved = res.solved
            i += len(part)
            if self.move_delay_s > 0:
                self._sleep(self.move_delay_s)
        return total

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while True:
            left = end - time.monotonic()
            if left <= 0 or self.control.stopped:
                return
            time.sleep(min(left, 0.05))

    def declare_done(self) -> Dict[str, Any]:
        self.metrics.requests += 1
        self.finished_by_agent = True
        return {"solved": self.env.is_solved()}

    # ------------------------------------------------------ protocolo JSON
    def handle(self, request: Any) -> Dict[str, Any]:
        rid = request.get("id") if isinstance(request, dict) else None
        try:
            if not isinstance(request, dict):
                raise ValueError("la petición debe ser un objeto JSON")
            cmd = request.get("cmd")
            if cmd == "hello":
                result = {"protocol": PROTOCOL_NAME, "version": PROTOCOL_VERSION,
                          "commands": ["hello", "dimensions", "get_state", "legal_moves", "apply_move",
                                       "apply_moves", "is_solved", "stats", "done"],
                          **self.env.describe()}
            elif cmd == "dimensions":
                result = self.dimensions()
            elif cmd == "get_state":
                result = {"state": self.get_state(request.get("format", "facelets"))}
            elif cmd == "legal_moves":
                result = self.legal_moves(bool(request.get("enumerate", False)),
                                          bool(request.get("include_wide", True)),
                                          int(request.get("limit", 100_000)))
            elif cmd == "apply_move":
                result = self.apply_move(str(request["move"])).to_dict()
            elif cmd == "apply_moves":
                result = self.apply_moves(request["moves"]).to_dict()
            elif cmd == "is_solved":
                result = {"solved": self.is_solved()}
            elif cmd == "stats":
                result = self.stats()
            elif cmd == "done":
                result = self.declare_done()
            else:
                raise ValueError(f"comando desconocido: {cmd!r}")
            resp: Dict[str, Any] = {"ok": True, "result": result}
            if cmd in ("apply_move", "apply_moves") and result.get("invalid"):
                resp = {"ok": False, "result": result,
                        "error": {"type": "InvalidMove", "message": result.get("error")}}
        except TrialStopped as exc:
            resp = {"ok": False, "error": {"type": "TrialStopped", "message": str(exc)}}
        except KeyError as exc:
            resp = {"ok": False, "error": {"type": "BadRequest", "message": f"falta el campo {exc}"}}
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
        if rid is not None:
            resp["id"] = rid
        return resp
