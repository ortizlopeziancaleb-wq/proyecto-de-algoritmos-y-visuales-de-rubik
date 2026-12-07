"""Orquestación del laboratorio (independiente de la interfaz gráfica).

Flujo de una prueba real:

1. ``create_cube(n)`` — estimación de recursos y creación.
2. ``scramble(cfg)`` — mezcla reproducible (la secuencia queda en el registro
   privado del laboratorio).
3. ``start_trial(participant)`` — la prueba corre en segundo plano; el
   participante solo ve la pasarela (estado, movimientos legales…).
4. Al terminar, el laboratorio comprueba por sí mismo si el cubo está
   resuelto y guarda el resultado.

La interfaz gráfica y la CLI usan esta misma clase.
"""

from __future__ import annotations

import shlex
from typing import Callable, List, Optional

from rubik_engine import CancellationToken, ResourceLimits
from rubik_engine.resources import OperationCancelled, TimeLimitExceeded

from .agents.gateway import AgentGateway, LimitReached
from .agents.participants import RandomAgent, SubprocessAgent, TcpAgent
from .core.control import ExecutionControl, TrialRunner, TrialStopped
from .core.metrics import TrialMetrics
from .core.participant import Participant, ParticipantContext
from .core.results import ResultsStore, make_condition_key
from .rubik.environment import RubikEnvironment
from .rubik.generator import GenerationPlan, ScrambleConfig, plan_cube
from .rubik.participants import EngineReferenceParticipant, SolverParticipant


class ResourceRiskError(RuntimeError):
    """Crear el cubo supone un riesgo de recursos que no se ha confirmado."""

    def __init__(self, plan: GenerationPlan):
        super().__init__(plan.message)
        self.plan = plan


def make_participant(spec: str, seed: Optional[int] = None) -> Participant:
    """Crea un participante a partir de una especificación textual.

    * ``solver:<nombre>`` (p. ej. ``solver:reference``, ``solver:kociemba``)
    * ``reference`` — modo de referencia (validación del motor)
    * ``agent:random[:presupuesto]``
    * ``subprocess:<comando>`` — agente externo por stdin/stdout
    * ``tcp[:puerto]`` — agente externo por TCP local
    """
    kind, _, rest = spec.partition(":")
    if kind == "solver":
        return SolverParticipant(rest or "reference")
    if kind == "reference":
        return EngineReferenceParticipant()
    if kind == "agent":
        name, _, arg = rest.partition(":")
        if name in ("", "random"):
            return RandomAgent(seed=seed, budget=int(arg) if arg else 1000)
        raise ValueError(f"agente desconocido: {name!r}")
    if kind == "subprocess":
        if not rest:
            raise ValueError("falta el comando del agente externo")
        return SubprocessAgent(shlex.split(rest))
    if kind == "tcp":
        return TcpAgent(port=int(rest) if rest else 0)
    raise ValueError(f"participante desconocido: {spec!r}")


class Trial:
    """Una prueba en curso: participante + pasarela + métricas + hilo."""

    def __init__(self, lab: "Laboratory", participant: Participant, time_limit_s: Optional[float],
                 max_moves: Optional[int], move_delay_s: float, log: Optional[Callable[[str], None]],
                 on_finish: Optional[Callable[["Trial"], None]] = None):
        env = lab.require_env()
        self.lab = lab
        self.env = env
        self.participant = participant
        self.log = log
        self._on_finish = on_finish
        sc = env.scramble_config
        mode = {"reference": "reference", "solver": "real", "agent": "agent"}.get(participant.kind, "manual")
        self.metrics = TrialMetrics(
            participant_id=participant.id, participant_name=participant.name,
            participant_kind=participant.kind, environment=env.kind, n=env.n, mode=mode,
            scramble_seed=sc.seed if sc else None, scramble_length=sc.length if sc else 0,
            scramble_kind=sc.kind if sc else "", is_solver_result=participant.is_solver_result,
            state_bytes=env.state_bytes,
            condition_key=make_condition_key(env.kind, env.n, sc.seed if sc else None,
                                             sc.length if sc else 0, sc.kind if sc else "",
                                             time_limit_s, max_moves))
        self.runner = TrialRunner(self._target, self._finished, name=f"trial-{participant.name}")
        self.control: ExecutionControl = self.runner.control
        self.gateway = AgentGateway(env, self.control, self.metrics, max_moves=max_moves,
                                    time_limit_s=time_limit_s, move_delay_s=move_delay_s)
        private = {}
        if participant.kind == "reference":
            private["inverse_scramble"] = env.inverse_scramble()
        self.context = ParticipantContext(self.control, time_limit_s, log, private)
        self.record: Optional[dict] = None

    def _emit(self, msg: str) -> None:
        if self.log:
            self.log(msg)

    def _target(self, control: ExecutionControl):
        m = self.metrics
        m.begin()
        status, error = "unsolved", None
        try:
            self.participant.run(self.gateway, self.context)
        except LimitReached as exc:
            status, error = ("timeout" if "tiempo" in str(exc) else "limit"), str(exc)
        except TimeLimitExceeded as exc:
            status, error = "timeout", str(exc)
        except (TrialStopped, OperationCancelled) as exc:
            status, error = "stopped", str(exc)
        except Exception as exc:  # noqa: BLE001
            status, error = "error", f"{type(exc).__name__}: {exc}"
        # Comprobación independiente del laboratorio sobre su propio estado.
        solved = self.env.is_solved()
        if status in ("unsolved",) or (solved and status not in ("error",)):
            status = "solved" if solved else "unsolved"
        if not self.participant.is_solver_result and status in ("solved", "unsolved"):
            # El modo de referencia valida el motor; nunca cuenta como resolución.
            status = "engine_ok" if solved else "engine_failed"
        m.paused_time_s = control.paused_time()
        m.end(status, verified=solved, error=error)
        return status

    def _finished(self, result, error) -> None:
        if error is not None:  # pragma: no cover - _target captura todo
            self.metrics.end("error", self.env.is_solved(), repr(error))
        self.record = self.metrics.to_record()
        if self.lab.store is not None:
            try:
                self.lab.store.append(self.record)
            except OSError as exc:  # pragma: no cover
                self._emit(f"No se pudo guardar el resultado: {exc}")
        st = self.metrics.status
        self._emit(f"Prueba terminada: {st} — {self.metrics.moves} movimientos, "
                   f"{self.metrics.invalid_moves} inválidos, {self.metrics.active_time_s():.3f} s"
                   + (" (validación del motor, no es una resolución)" if not self.participant.is_solver_result
                      else ""))
        if self._on_finish:
            self._on_finish(self)

    # Control --------------------------------------------------------------
    def start(self, paused: bool = False) -> None:
        self.runner.start(paused)

    def pause(self) -> None:
        self.runner.pause()

    def resume(self) -> None:
        self.runner.resume()

    def step(self, count: int = 1) -> None:
        self.runner.step(count)

    def stop(self) -> None:
        self.runner.stop()

    def join(self, timeout: Optional[float] = None) -> bool:
        return self.runner.join(timeout)

    @property
    def running(self) -> bool:
        return self.runner.running


class Laboratory:
    def __init__(self, store: Optional[ResultsStore] = None, limits: Optional[ResourceLimits] = None):
        self.store = store
        self.limits = limits
        self.env: Optional[RubikEnvironment] = None
        self.last_scramble_config: Optional[ScrambleConfig] = None
        self.last_scramble_record: Optional[dict] = None
        self.trial: Optional[Trial] = None

    # ------------------------------------------------------------- cubos
    def plan(self, n: int) -> GenerationPlan:
        return plan_cube(n, self.limits)

    def create_cube(self, n: int, accept_risk: bool = False) -> RubikEnvironment:
        plan = self.plan(n)
        if not plan.allowed:
            raise ResourceRiskError(plan)
        if plan.risk in ("warning", "danger") and not accept_risk:  # cubo grande: confirmar
            raise ResourceRiskError(plan)
        self._ensure_idle()
        self.env = RubikEnvironment(n, self.limits)
        self.last_scramble_record = None
        return self.env

    def require_env(self) -> RubikEnvironment:
        if self.env is None:
            raise RuntimeError("primero genere un cubo")
        return self.env

    def scramble(self, cfg: ScrambleConfig, token: Optional[CancellationToken] = None,
                 progress=None) -> dict:
        self._ensure_idle()
        rec = self.require_env().scramble(cfg, token, progress)
        self.last_scramble_config = ScrambleConfig(rec["length"], rec["seed"], rec["kind"])
        self.last_scramble_record = rec
        return rec

    def repeat_last_scramble(self, token=None, progress=None) -> dict:
        if self.last_scramble_config is None:
            raise RuntimeError("no hay mezcla anterior")
        return self.scramble(self.last_scramble_config, token, progress)

    def apply_manual(self, moves: str):
        self._ensure_idle()
        return self.require_env().step(moves)

    def reset_trial_state(self) -> None:
        """Vuelve al estado mezclado inicial (misma condición para otro participante)."""
        self._ensure_idle()
        self.require_env().reset()

    # ------------------------------------------------------------ pruebas
    def _ensure_idle(self) -> None:
        if self.trial is not None and self.trial.running:
            raise RuntimeError("hay una prueba en curso; deténgala primero")

    def start_trial(self, participant: Participant, time_limit_s: Optional[float] = None,
                    max_moves: Optional[int] = None, move_delay_s: float = 0.0, paused: bool = False,
                    log: Optional[Callable[[str], None]] = None,
                    on_finish: Optional[Callable[[Trial], None]] = None) -> Trial:
        self._ensure_idle()
        if participant.kind == "reference" and self.require_env().scramble_record is None:
            raise RuntimeError("el modo de referencia necesita una mezcla previa")
        trial = Trial(self, participant, time_limit_s, max_moves, move_delay_s, log, on_finish)
        self.trial = trial
        trial.start(paused)
        return trial

    def run_trial(self, participant: Participant, time_limit_s: Optional[float] = None,
                  max_moves: Optional[int] = None, log=None, timeout_s: Optional[float] = None) -> dict:
        """Ejecuta una prueba y espera a que termine (uso sin interfaz)."""
        trial = self.start_trial(participant, time_limit_s, max_moves, 0.0, False, log)
        if not trial.join(timeout_s):
            trial.stop()
            trial.join(10)
        return trial.record or trial.metrics.to_record()

    def compare(self, participants: List[Participant], n: int, cfg: ScrambleConfig,
                time_limit_s: Optional[float] = None, max_moves: Optional[int] = None,
                log=None) -> List[dict]:
        """Enfrenta varios participantes al **mismo** estado inicial y reglas."""
        if cfg.seed is None:
            import secrets

            cfg = ScrambleConfig(cfg.length, secrets.randbelow(2**31), cfg.kind)
        self.create_cube(n, accept_risk=True)
        self.scramble(cfg)
        records = []
        for p in participants:
            self.reset_trial_state()
            records.append(self.run_trial(p, time_limit_s, max_moves, log))
        return records
