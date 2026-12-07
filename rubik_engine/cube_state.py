"""Representación y almacenamiento del estado de un cubo N×N×N.

El estado es un array ``numpy.uint8`` de forma ``(6, N, N)``: una matriz por
cara en el orden ``U R F D L B``. El valor de cada celda es un color ``0..5``;
el color ``k`` es el que tiene la cara ``k`` en el estado resuelto estándar.
Ocupa 6·N² bytes.

El estado **no guarda historial**: es exactamente lo que se entrega a un
solucionador en el modo de resolución real.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Union

import numpy as np

from .cube_geometry import FACE_INDEX, FACE_NAMES
from .resources import ResourceLimits, check_dimension

COLOR_LETTERS = FACE_NAMES  # letra del color = cara a la que pertenece resuelto
_LETTER_TO_COLOR = {ch: i for i, ch in enumerate(COLOR_LETTERS)}
_LUT = np.full(256, 255, dtype=np.uint8)
for _ch, _i in _LETTER_TO_COLOR.items():
    _LUT[ord(_ch)] = _i
_LETTERS_ARR = np.frombuffer(COLOR_LETTERS.encode("ascii"), dtype=np.uint8)


class InvalidStateFormat(ValueError):
    """Los datos no describen un estado con el formato correcto."""


FaceRef = Union[int, str]


def _face(face: FaceRef) -> int:
    if isinstance(face, str):
        try:
            return FACE_INDEX[face.upper()]
        except KeyError:
            raise ValueError(f"cara desconocida: {face!r}") from None
    if not 0 <= int(face) < 6:
        raise ValueError(f"índice de cara fuera de rango: {face}")
    return int(face)


class CubeState:
    """Estado de pegatinas de un cubo N×N×N."""

    __slots__ = ("n", "data")

    def __init__(self, n: int, data: Optional[np.ndarray] = None,
                 limits: Optional[ResourceLimits] = None, copy: bool = True):
        check_dimension(n, limits)
        self.n = int(n)
        if data is None:
            self.data = np.repeat(np.arange(6, dtype=np.uint8), n * n).reshape(6, n, n)
        else:
            arr = np.asarray(data)
            if arr.shape != (6, n, n):
                raise InvalidStateFormat(f"se esperaba forma (6, {n}, {n}) y se recibió {arr.shape}")
            if arr.size and (arr.min() < 0 or arr.max() > 5):
                raise InvalidStateFormat("los colores deben estar en el rango 0..5")
            arr = arr.astype(np.uint8, copy=copy)
            self.data = np.ascontiguousarray(arr)

    # ------------------------------------------------------------------ fábrica
    @classmethod
    def solved(cls, n: int, limits: Optional[ResourceLimits] = None) -> "CubeState":
        return cls(n, limits=limits)

    def copy(self) -> "CubeState":
        return CubeState(self.n, self.data, copy=True)

    # ---------------------------------------------------------------- consultas
    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)

    def face(self, face: FaceRef) -> np.ndarray:
        """Vista de solo lectura de una cara (matriz N×N)."""
        view = self.data[_face(face)]
        view = view.view()
        view.flags.writeable = False
        return view

    def sticker(self, face: FaceRef, row: int, col: int) -> int:
        return int(self.data[_face(face), row, col])

    def set_sticker(self, face: FaceRef, row: int, col: int, color: Union[int, str]) -> None:
        """Modifica una pegatina (puede producir estados no resolubles)."""
        if isinstance(color, str):
            color = _LETTER_TO_COLOR[color.upper()]
        if not 0 <= int(color) <= 5:
            raise ValueError("color fuera de rango 0..5")
        self.data[_face(face), row, col] = color

    def is_solved(self) -> bool:
        """Cierto si las seis caras son uniformes."""
        flat = self.data.reshape(6, -1)
        return bool(np.all(flat == flat[:, :1]))

    def color_counts(self) -> np.ndarray:
        return np.bincount(self.data.reshape(-1), minlength=6)

    # ---------------------------------------------------------- serialización
    def to_facelets(self) -> str:
        """Cadena de 6·N² letras (``URFDLB``), cara a cara y fila a fila."""
        return _LETTERS_ARR[self.data.reshape(-1)].tobytes().decode("ascii")

    @classmethod
    def from_facelets(cls, n: int, text: str, limits: Optional[ResourceLimits] = None) -> "CubeState":
        text = "".join(text.split())
        if len(text) != 6 * n * n:
            raise InvalidStateFormat(f"se esperaban {6 * n * n} letras y hay {len(text)}")
        raw = np.frombuffer(text.upper().encode("ascii", errors="replace"), dtype=np.uint8)
        colors = _LUT[raw]
        if np.any(colors == 255):
            raise InvalidStateFormat("solo se admiten las letras U, R, F, D, L, B")
        return cls(n, colors.reshape(6, n, n), limits=limits, copy=False)

    def to_dict(self, compact: bool = False) -> Dict:
        """Representación JSON. ``compact`` usa una única cadena de facelets."""
        if compact:
            return {"n": self.n, "facelets": self.to_facelets()}
        s = self.to_facelets()
        nn = self.n * self.n
        return {
            "n": self.n,
            "faces": {
                FACE_NAMES[f]: [s[f * nn + r * self.n: f * nn + (r + 1) * self.n] for r in range(self.n)]
                for f in range(6)
            },
        }

    @classmethod
    def from_dict(cls, payload: Dict, limits: Optional[ResourceLimits] = None) -> "CubeState":
        try:
            n = int(payload["n"])
        except (KeyError, TypeError, ValueError):
            raise InvalidStateFormat("falta el campo entero 'n'") from None
        if "facelets" in payload:
            return cls.from_facelets(n, payload["facelets"], limits)
        if "faces" in payload:
            faces = payload["faces"]
            parts = []
            for name in FACE_NAMES:
                if name not in faces:
                    raise InvalidStateFormat(f"falta la cara {name}")
                value = faces[name]
                parts.append("".join(value) if isinstance(value, (list, tuple)) else str(value))
            return cls.from_facelets(n, "".join(parts), limits)
        raise InvalidStateFormat("se esperaba 'facelets' o 'faces'")

    def to_net(self) -> str:
        """Red desplegada en texto (útil en consola para N pequeños)."""
        n = self.n
        s = self.to_facelets()
        nn = n * n

        def row(face: int, r: int) -> str:
            return " ".join(s[face * nn + r * n: face * nn + (r + 1) * n])

        pad = " " * (2 * n)
        lines = [pad + row(0, r) for r in range(n)]
        for r in range(n):
            lines.append(" ".join(row(f, r) for f in (4, 2, 1, 5)))
        lines += [pad + row(3, r) for r in range(n)]
        return "\n".join(lines)

    # -------------------------------------------------------------- utilidades
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CubeState):
            return NotImplemented
        return self.n == other.n and np.array_equal(self.data, other.data)

    def __hash__(self) -> int:
        return hash((self.n, self.data.tobytes()))

    def __repr__(self) -> str:
        return f"CubeState(n={self.n}, solved={self.is_solved()})"

    # Atajos que delegan en el motor de movimientos.
    def apply(self, moves: Union[str, Iterable], token=None) -> "CubeState":
        """Aplica movimientos (texto o lista de :class:`Move`) en el sitio."""
        from .cube_moves import apply_moves

        apply_moves(self, moves, token=token)
        return self
