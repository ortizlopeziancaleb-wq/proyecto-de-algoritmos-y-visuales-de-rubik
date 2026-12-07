"""Generación de mezclas reproducibles.

Una mezcla es una secuencia de movimientos legales generada con un
``random.Random(seed)`` propio, de modo que la misma semilla, dimensión, tipo
y longitud producen siempre la misma secuencia. Aplicar movimientos legales a
un cubo resuelto produce, por construcción, un estado válido.

Tipos de mezcla
---------------
* ``"outer"``: solo giros de caras exteriores (``R``, ``U'``…).
* ``"wca"``: estilo WCA; en N ≥ 4 incluye giros anchos ``Rw``, ``3Rw``…
  hasta ⌊N/2⌋ capas.
* ``"layers"``: giros de una única capa cualquiera (``3R``…), útil para
  mezclar todas las órbitas de cubos grandes.

Se evita repetir la misma cara de forma consecutiva y, para caras opuestas
consecutivas, se impone un orden para no generar redundancias triviales.
"""

from __future__ import annotations

import random
import secrets
from dataclasses import dataclass, field
from typing import List, Optional

from .cube_geometry import FACE_NAMES, OPPOSITE
from .cube_moves import Move, format_moves, invert_moves

SCRAMBLE_TYPES = ("wca", "outer", "layers")


def default_scramble_length(n: int) -> int:
    if n <= 1:
        return 0
    if n == 2:
        return 11
    if n == 3:
        return 25
    return 20 * (n - 2)


@dataclass
class Scramble:
    n: int
    moves: List[Move]
    seed: int
    kind: str = "wca"
    metadata: dict = field(default_factory=dict)

    def __str__(self) -> str:
        return format_moves(self.moves)

    def __len__(self) -> int:
        return len(self.moves)

    def inverse(self) -> List[Move]:
        return invert_moves(self.moves)

    def to_dict(self) -> dict:
        return {"n": self.n, "seed": self.seed, "kind": self.kind,
                "length": len(self.moves), "moves": str(self)}


class Scrambler:
    """Generador de mezclas. Sin semilla se elige una aleatoria (y se registra)."""

    def __init__(self, seed: Optional[int] = None):
        self.seed = int(seed) if seed is not None else secrets.randbelow(2**31)
        self._rng = random.Random(self.seed)

    def generate(self, n: int, length: Optional[int] = None, kind: str = "wca") -> Scramble:
        if kind not in SCRAMBLE_TYPES:
            raise ValueError(f"tipo de mezcla desconocido: {kind!r}; opciones {SCRAMBLE_TYPES}")
        if length is None:
            length = default_scramble_length(n)
        if length < 0:
            raise ValueError("la longitud debe ser >= 0")
        rng = self._rng
        moves: List[Move] = []
        last_face: Optional[int] = None
        prev_face: Optional[int] = None
        if n == 1:
            # Un 1x1x1 solo puede girar entero.
            faces = ["R", "U", "F"]
            for _ in range(length):
                moves.append(Move(rng.choice(faces), 1, 1, rng.choice((1, 2, 3))))
            return Scramble(n, moves, self.seed, kind)
        while len(moves) < length:
            f = rng.randrange(6)
            if f == last_face:
                continue
            # Evita "U D U" y fija un orden para pares opuestos consecutivos.
            if last_face is not None and f == OPPOSITE[last_face]:
                if f < last_face or prev_face == f:
                    continue
            face = FACE_NAMES[f]
            turns = rng.choice((1, 2, 3))
            if kind == "outer" or n <= 3:
                mv = Move(face, 1, 1, turns)
            elif kind == "wca":
                width = rng.randint(1, n // 2)
                mv = Move(face, 1, width, turns)
            else:  # layers
                depth = rng.randint(1, (n + 1) // 2)
                # Las capas de la mitad opuesta se generan desde la cara opuesta.
                mv = Move(face, depth, depth, turns)
            moves.append(mv)
            prev_face, last_face = last_face, f
        return Scramble(n, moves, self.seed, kind)


def generate_scramble(n: int, length: Optional[int] = None, seed: Optional[int] = None,
                      kind: str = "wca") -> Scramble:
    """Atajo: ``Scrambler(seed).generate(n, length, kind)``."""
    return Scrambler(seed).generate(n, length, kind)
