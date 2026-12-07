"""Generador de cubos: estimación de recursos antes de crear y configuración de mezclas.

Se apoya exclusivamente en la interfaz pública de ``rubik_engine``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from rubik_engine import ResourceLimits, estimate_resources
from rubik_engine.cube_scrambler import SCRAMBLE_TYPES, default_scramble_length
from rubik_engine.resources import available_memory_bytes, describe_bytes

PRESET_SIZES = (2, 3, 4, 5, 7, 10, 20, 50, 100, 500, 1000)

#: Longitud máxima por defecto de una mezcla (el usuario puede subirla).
DEFAULT_MAX_SCRAMBLE = 2000


@dataclass
class GenerationPlan:
    n: int
    state_bytes: int
    working_bytes: int
    renderer_bytes: int
    total_bytes: int
    available_bytes: Optional[int]
    budget_bytes: int
    risk: str  # "ok", "warning", "danger", "impossible"
    message: str

    @property
    def allowed(self) -> bool:
        return self.risk != "impossible"

    def to_dict(self) -> dict:
        return dict(self.__dict__)


def renderer_bytes(n: int, max_texture: int = 256) -> int:
    """Memoria que necesita el motor visual (texturas o polígonos)."""
    t = min(n, max_texture)
    return 6 * t * t * 4 * 2  # RGBA + copia


def plan_cube(n: int, limits: Optional[ResourceLimits] = None) -> GenerationPlan:
    """Estima memoria y riesgo de crear un cubo de lado ``n``."""
    if n < 1:
        raise ValueError("la dimensión debe ser >= 1")
    est = estimate_resources(n, limits)
    rend = renderer_bytes(n)
    # Estado de la prueba + copia para el motor visual + memoria de trabajo del motor.
    total = est["working_bytes"] + est["state_bytes"] + rend
    avail = available_memory_bytes()
    budget = est["budget_bytes"]
    if total > budget:
        risk = "impossible"
        msg = (f"Se necesitan ~{describe_bytes(total)} y el presupuesto es {describe_bytes(budget)}. "
               "No se creará el cubo.")
    elif avail is not None and total > 0.25 * avail:
        risk = "danger"
        msg = (f"~{describe_bytes(total)}: más del 25 % de la memoria disponible "
               f"({describe_bytes(avail)}). Riesgo de agotar recursos.")
    elif total > 256 * 2**20:
        risk = "warning"
        msg = f"~{describe_bytes(total)}: cubo grande; las operaciones pueden ser lentas."
    else:
        risk = "ok"
        msg = f"~{describe_bytes(total)} de memoria estimada."
    return GenerationPlan(n, est["state_bytes"], est["working_bytes"], rend, total, avail, budget, risk, msg)


@dataclass
class ScrambleConfig:
    """Configuración reproducible de una mezcla."""

    length: Optional[int] = None  # None = recomendada para N
    seed: Optional[int] = None  # None = aleatoria (se registra la elegida)
    kind: str = "wca"

    def resolved_length(self, n: int) -> int:
        if self.length is not None:
            return int(self.length)
        return recommended_scramble_length(n)

    def validate(self) -> None:
        if self.kind not in SCRAMBLE_TYPES:
            raise ValueError(f"tipo de mezcla desconocido {self.kind!r}")
        if self.length is not None and self.length < 0:
            raise ValueError("la longitud de mezcla debe ser >= 0")


def recommended_scramble_length(n: int) -> int:
    return min(default_scramble_length(n), DEFAULT_MAX_SCRAMBLE)


def estimate_scramble_cost(n: int, cfg: ScrambleConfig) -> dict:
    """Coste aproximado de aplicar la mezcla.

    Constantes medidas con el motor (numpy, un núcleo): giro ancho WCA ≈ copia
    de ~2·N² pegatinas; giro de una capa ≈ 4·N (más el cálculo de su permutación si no está en caché); giro exterior ≈ 4·N + N²
    (rotación de la cara). Es una estimación orientativa para la interfaz.
    """
    length = cfg.resolved_length(n)
    if cfg.kind == "wca" and n > 3:
        per_move = 2.0 * n * n
    elif cfg.kind == "layers":
        # Capas sueltas: domina calcular (y cachear) la permutación del anillo.
        per_move = 4.0 * n * 260
    else:
        per_move = 4.0 * n + n * n
    ops = length * per_move
    seconds = length * 2e-5 + ops * 1.1e-9
    return {"moves": length, "elementary_ops": int(ops), "approx_seconds": seconds}
