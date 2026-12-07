"""Interfaz pública del motor.

Dos niveles:

* :class:`Cube` — objeto con estado + estadísticas, para uso directo en Python.
* :class:`RubikEngine` — gestor de varios cubos identificados por ``cube_id``
  con un despachador JSON (:meth:`RubikEngine.handle`) pensado para otros
  programas y agentes de IA (ver ``docs/API.md``).

En ningún caso se entrega a un solucionador la mezcla aplicada: los
solucionadores solo reciben una copia del estado actual.
"""

from __future__ import annotations

import itertools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Union

from . import __version__
from .cube_moves import (
    Move,
    MoveError,
    MovesLike,
    enumerate_legal_moves,
    format_moves,
    get_engine,
    invert_moves,
    legal_move_grammar,
    parse_moves,
)
from .cube_scrambler import Scramble, Scrambler
from .cube_state import CubeState
from .cube_validator import validate_state, verify_solution
from .evaluation import solve_state
from .resources import (
    EngineError,
    ResourceLimits,
    check_dimension,
    describe_bytes,
    estimate_state_bytes,
    estimate_working_bytes,
    get_default_limits,
)
from .solver_interface import Solver, get_solver, solver_infos


@dataclass
class CubeStats:
    moves_applied: int = 0
    move_calls: int = 0
    invalid_moves: int = 0
    scrambles: int = 0
    solves_requested: int = 0
    solves_verified: int = 0
    last_solve: Optional[dict] = None
    created_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return dict(self.__dict__)


class Cube:
    """Cubo N×N×N con historial de estadísticas.

    >>> c = Cube(3)
    >>> c.apply("R U R' U'")
    >>> c.is_solved()
    False
    >>> res = c.solve(apply=True)
    >>> c.is_solved(), res.verified
    (True, True)
    """

    def __init__(self, n: int, limits: Optional[ResourceLimits] = None):
        self.limits = limits or get_default_limits()
        check_dimension(n, self.limits)
        self.n = n
        self.state = CubeState(n, limits=self.limits)
        self.stats = CubeStats()
        # Mezcla aplicada (solo para el modo de referencia; nunca se pasa al solver).
        self._scramble: Optional[Scramble] = None
        self._state_before_scramble: Optional[CubeState] = None

    # ------------------------------------------------------------- consultas
    def is_solved(self) -> bool:
        return self.state.is_solved()

    def get_state(self, compact: bool = True) -> dict:
        return self.state.to_dict(compact=compact)

    def facelets(self) -> str:
        return self.state.to_facelets()

    def validate(self) -> dict:
        return validate_state(self.state).to_dict()

    def legal_moves(self) -> dict:
        return legal_move_grammar(self.n)

    # ------------------------------------------------------------ movimientos
    def apply(self, moves: MovesLike) -> List[Move]:
        try:
            parsed = parse_moves(moves, self.n, self.limits.max_moves)
        except MoveError:
            self.stats.invalid_moves += 1
            raise
        get_engine(self.n).apply_sequence(self.state.data, parsed)
        self.stats.moves_applied += len(parsed)
        self.stats.move_calls += 1
        return parsed

    def reset(self) -> None:
        self.state = CubeState(self.n, limits=self.limits)
        self._scramble = None
        self._state_before_scramble = None

    def set_state(self, state: Union[CubeState, dict, str]) -> None:
        if isinstance(state, str):
            state = CubeState.from_facelets(self.n, state, self.limits)
        elif isinstance(state, dict):
            state = CubeState.from_dict(state, self.limits)
        if state.n != self.n:
            raise ValueError("dimensión distinta")
        self.state = state.copy()
        self._scramble = None
        self._state_before_scramble = None

    def scramble(self, length: Optional[int] = None, seed: Optional[int] = None, kind: str = "wca") -> Scramble:
        """Mezcla el cubo. La secuencia se guarda internamente para el modo de
        referencia, pero no se entrega a los solucionadores."""
        sc = Scrambler(seed).generate(self.n, length, kind)
        self._state_before_scramble = self.state.copy()
        get_engine(self.n).apply_sequence(self.state.data, sc.moves)
        self._scramble = sc
        self.stats.scrambles += 1
        self.stats.moves_applied += len(sc)
        return sc

    # ------------------------------------------------------------ evaluación
    def reference_check(self) -> dict:
        """Modo de referencia sobre la última mezcla: aplica su inversa a una copia
        y comprueba que se recupera el estado previo. No resuelve nada."""
        if self._scramble is None or self._state_before_scramble is None:
            raise EngineError("no hay mezcla registrada para el modo de referencia")
        work = self.state.copy()
        get_engine(self.n).apply_sequence(work.data, self._scramble.inverse())
        return {"mode": "reference", "is_solver_result": False,
                "recovered_original": work == self._state_before_scramble,
                "scramble_length": len(self._scramble), "seed": self._scramble.seed,
                "note": "valida el motor invirtiendo la mezcla; no es una resolución"}

    def solve(self, solver: Union[str, Solver, None] = None, apply: bool = False,
              time_limit_s: Optional[float] = None, options: Optional[dict] = None, progress=None):
        """Modo real: el solucionador recibe solo una copia del estado actual."""
        if isinstance(solver, str) or solver is None:
            solver = get_solver(solver or "reference")
        self.stats.solves_requested += 1
        result = solve_state(self.state.copy(), solver, time_limit_s, options, progress=progress)
        if result.verified:
            self.stats.solves_verified += 1
        self.stats.last_solve = result.to_dict(include_moves=False)
        if apply and result.verified:
            get_engine(self.n).apply_sequence(self.state.data, result.moves)
            self.stats.moves_applied += result.move_count
        return result

    def verify(self, moves: MovesLike) -> dict:
        return verify_solution(self.state, moves).to_dict()

    def statistics(self) -> dict:
        d = self.stats.to_dict()
        d.update(n=self.n, solved=self.is_solved(), state_bytes=self.state.nbytes)
        return d


def estimate_resources(n: int, limits: Optional[ResourceLimits] = None) -> dict:
    """Estimación de memoria para un cubo de lado ``n`` y si cabe en el presupuesto."""
    limits = limits or get_default_limits()
    need = estimate_working_bytes(n)
    budget = limits.memory_budget()
    return {"n": n, "state_bytes": estimate_state_bytes(n), "working_bytes": need,
            "budget_bytes": budget, "fits": need <= budget,
            "human": {"state": describe_bytes(estimate_state_bytes(n)), "working": describe_bytes(need),
                      "budget": describe_bytes(budget)}}


class RubikEngine:
    """Gestor de cubos con protocolo JSON (petición → respuesta)."""

    PROTOCOL_VERSION = 1

    def __init__(self, limits: Optional[ResourceLimits] = None, expose_scramble: bool = False):
        self.limits = limits or get_default_limits()
        self.expose_scramble = expose_scramble
        self._cubes: Dict[str, Cube] = {}
        self._lock = threading.RLock()
        self._counter = itertools.count(1)

    # ---------------------------------------------------------- API Python
    def create_cube(self, n: int, cube_id: Optional[str] = None) -> str:
        cube = Cube(int(n), self.limits)
        with self._lock:
            cid = cube_id or f"cube-{next(self._counter)}"
            self._cubes[cid] = cube
        return cid

    def cube(self, cube_id: str) -> Cube:
        try:
            return self._cubes[cube_id]
        except KeyError:
            raise KeyError(f"cubo desconocido: {cube_id!r}") from None

    def delete_cube(self, cube_id: str) -> None:
        with self._lock:
            self._cubes.pop(cube_id, None)

    def list_cubes(self) -> List[dict]:
        return [{"cube_id": k, "n": c.n, "solved": c.is_solved()} for k, c in self._cubes.items()]

    # ------------------------------------------------------- protocolo JSON
    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Procesa una petición ``{"cmd": ..., ...}`` y devuelve
        ``{"ok": true, "result": ...}`` o ``{"ok": false, "error": {...}}``.
        Si la petición trae ``"id"`` se devuelve en la respuesta."""
        rid = request.get("id") if isinstance(request, dict) else None
        try:
            if not isinstance(request, dict):
                raise ValueError("la petición debe ser un objeto JSON")
            cmd = request.get("cmd")
            handler = getattr(self, f"_cmd_{cmd}", None) if isinstance(cmd, str) else None
            if handler is None:
                raise ValueError(f"comando desconocido: {cmd!r}")
            result = handler(request)
            resp = {"ok": True, "result": result}
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": {"type": type(exc).__name__, "message": str(exc)}}
        if rid is not None:
            resp["id"] = rid
        return resp

    # Comandos -------------------------------------------------------------
    def _cmd_version(self, req):
        return {"engine": __version__, "protocol": self.PROTOCOL_VERSION}

    def _cmd_help(self, req):
        return sorted(name[5:] for name in dir(self) if name.startswith("_cmd_"))

    def _cmd_estimate(self, req):
        return estimate_resources(int(req["n"]), self.limits)

    def _cmd_create(self, req):
        cid = self.create_cube(int(req["n"]), req.get("cube_id"))
        return {"cube_id": cid, "n": int(req["n"])}

    def _cmd_delete(self, req):
        self.delete_cube(req["cube_id"])
        return {"deleted": req["cube_id"]}

    def _cmd_list(self, req):
        return self.list_cubes()

    def _cmd_get_state(self, req):
        c = self.cube(req["cube_id"])
        return c.get_state(compact=req.get("format", "facelets") == "facelets")

    def _cmd_set_state(self, req):
        c = self.cube(req["cube_id"])
        c.set_state(req["state"])
        return {"validation": c.validate()}

    def _cmd_dimensions(self, req):
        return {"n": self.cube(req["cube_id"]).n}

    def _cmd_legal_moves(self, req):
        c = self.cube(req["cube_id"])
        out = legal_move_grammar(c.n)
        if req.get("enumerate"):
            out["moves"] = enumerate_legal_moves(c.n, include_wide=bool(req.get("include_wide", True)),
                                                 limit=int(req.get("limit", 100_000)))
        return out

    def _cmd_apply(self, req):
        c = self.cube(req["cube_id"])
        parsed = c.apply(req["moves"])
        return {"applied": len(parsed), "solved": c.is_solved()}

    def _cmd_is_solved(self, req):
        return {"solved": self.cube(req["cube_id"]).is_solved()}

    def _cmd_validate(self, req):
        return self.cube(req["cube_id"]).validate()

    def _cmd_reset(self, req):
        self.cube(req["cube_id"]).reset()
        return {"reset": True}

    def _cmd_scramble(self, req):
        c = self.cube(req["cube_id"])
        sc = c.scramble(req.get("length"), req.get("seed"), req.get("kind", "wca"))
        out = {"length": len(sc), "kind": sc.kind}
        if self.expose_scramble or req.get("reveal"):
            out.update(seed=sc.seed, moves=str(sc))
        return out

    def _cmd_reference_check(self, req):
        return self.cube(req["cube_id"]).reference_check()

    def _cmd_solve(self, req):
        c = self.cube(req["cube_id"])
        res = c.solve(req.get("solver"), apply=bool(req.get("apply", False)),
                      time_limit_s=req.get("time_limit_s"), options=req.get("options"))
        return res.to_dict(include_moves=bool(req.get("include_moves", True)))

    def _cmd_verify(self, req):
        return self.cube(req["cube_id"]).verify(req["moves"])

    def _cmd_stats(self, req):
        if "cube_id" in req:
            return self.cube(req["cube_id"]).statistics()
        return {"cubes": len(self._cubes),
                "total_moves": sum(c.stats.moves_applied for c in self._cubes.values())}

    def _cmd_solvers(self, req):
        return solver_infos()

    def _cmd_invert(self, req):
        n = int(req["n"])
        return {"moves": format_moves(invert_moves(parse_moves(req["moves"], n)))}
