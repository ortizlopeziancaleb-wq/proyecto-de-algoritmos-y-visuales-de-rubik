"""Entorno de pruebas "cubo Rubik N×N×N" construido sobre ``rubik_engine``.

* El estado lo posee el laboratorio: los participantes solo actúan a través
  de :meth:`step` (normalmente vía la pasarela de agentes).
* La mezcla se guarda en privado (``_scramble``): sirve para repetirla y para
  el modo de referencia, pero no se expone en :meth:`describe` ni en
  :meth:`observe`.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from rubik_engine import Cube, CubeState, ResourceLimits, Scrambler, parse_moves
from rubik_engine.cube_moves import MoveError, enumerate_legal_moves, get_engine, legal_move_grammar

from ..core.environment import Environment
from .generator import ScrambleConfig


class RubikEnvironment(Environment):
    kind = "rubik"

    def __init__(self, n: int, limits: Optional[ResourceLimits] = None):
        super().__init__()
        self.n = int(n)
        self.limits = limits
        self._cube = Cube(self.n, limits)  # comprueba recursos antes de reservar memoria
        self._initial = self._cube.state.copy()
        self._scramble = None
        self._scramble_config: Optional[ScrambleConfig] = None

    # ------------------------------------------------------------- mezcla
    def scramble(self, cfg: ScrambleConfig, token=None, progress=None) -> dict:
        """Mezcla desde el estado resuelto. Devuelve datos **para el registro
        del laboratorio** (no para los participantes)."""
        cfg.validate()
        sc = Scrambler(cfg.seed).generate(self.n, cfg.resolved_length(self.n), cfg.kind)
        with self.lock:
            state = CubeState(self.n, limits=self.limits)
            eng = get_engine(self.n)
            chunk = 256
            total = len(sc.moves)
            for i in range(0, total, chunk):
                if token is not None:
                    token.check()
                eng.apply_sequence(state.data, sc.moves[i:i + chunk])
                if progress is not None:
                    progress(min(1.0, (i + chunk) / max(1, total)))
            self._cube.set_state(state)
            self._initial = state.copy()
            self._scramble = sc
            self._scramble_config = ScrambleConfig(len(sc.moves), sc.seed, sc.kind)
            self.version += 1
            self.clear_events()
        return {"seed": sc.seed, "length": len(sc), "kind": sc.kind, "moves": str(sc)}

    @property
    def scramble_record(self) -> Optional[dict]:
        """Registro privado de la mezcla (solo para el laboratorio)."""
        if self._scramble is None:
            return None
        return {"seed": self._scramble.seed, "length": len(self._scramble), "kind": self._scramble.kind,
                "moves": str(self._scramble)}

    @property
    def scramble_config(self) -> Optional[ScrambleConfig]:
        return self._scramble_config

    def inverse_scramble(self) -> List[str]:
        if self._scramble is None:
            return []
        return [str(m) for m in self._scramble.inverse()]

    # -------------------------------------------------------- Environment
    def describe(self) -> Dict[str, Any]:
        return {"environment": self.kind, "n": self.n, "faces": "URFDLB",
                "state_format": "facelets: 6*N*N letras URFDLB, cara a cara, fila a fila",
                "goal": "las seis caras de un solo color"}

    def observe(self, fmt: str = "facelets") -> Any:
        with self.lock:
            if fmt in ("facelets", "default"):
                return self._cube.state.to_facelets()
            if fmt == "faces":
                return self._cube.state.to_dict(compact=False)["faces"]
            if fmt == "array":
                return self._cube.state.data.copy()
        raise ValueError(f"formato de observación desconocido: {fmt!r}")

    def state_copy(self) -> CubeState:
        with self.lock:
            return self._cube.state.copy()

    def sample_faces(self, max_size: int) -> np.ndarray:
        """Copia submuestreada (para el motor visual de cubos grandes).

        Se toman ``max_size`` filas/columnas repartidas uniformemente e
        incluyendo siempre la primera y la última (las capas exteriores, que
        son las que más se giran). Es un nivel de detalle: capas internas
        sueltas pueden no aparecer en la imagen.
        """
        with self.lock:
            data = self._cube.state.data
            if self.n <= max_size:
                return data.copy()
            idx = np.unique(np.linspace(0, self.n - 1, max_size).round().astype(np.int64))
            return data[:, idx][:, :, idx]

    def legal_actions(self, enumerate_all: bool = False, include_wide: bool = True,
                      limit: int = 100_000) -> Dict[str, Any]:
        out = legal_move_grammar(self.n)
        if enumerate_all:
            out["moves"] = enumerate_legal_moves(self.n, include_wide=include_wide, limit=limit)
        return out

    def validate_actions(self, actions: Any) -> Optional[str]:
        """Devuelve un mensaje de error si alguna acción no es legal (sin aplicar nada)."""
        try:
            parse_moves(actions, self.n)
        except (MoveError, ValueError) as exc:
            return str(exc)
        return None

    def _apply(self, actions: Any) -> List[str]:
        try:
            moves = parse_moves(actions, self.n)
        except MoveError as exc:
            raise ValueError(str(exc)) from None
        get_engine(self.n).apply_sequence(self._cube.state.data, moves)
        return [str(m) for m in moves]

    def is_solved(self) -> bool:
        with self.lock:
            return self._cube.state.is_solved()

    def reset(self) -> None:
        """Vuelve al estado mezclado inicial (para repetir la prueba)."""
        with self.lock:
            self._cube.set_state(self._initial)
            self.version += 1
            self.clear_events()

    def reset_solved(self) -> None:
        with self.lock:
            self._cube.reset()
            self._initial = self._cube.state.copy()
            self._scramble = None
            self._scramble_config = None
            self.version += 1
            self.clear_events()

    @property
    def state_bytes(self) -> int:
        return self._cube.state.nbytes
