"""Validación de estados y comprobación de soluciones.

:func:`validate_state` aplica condiciones **necesarias y suficientes** de
resolubilidad para cualquier N:

* forma y rango de colores; N² pegatinas de cada color;
* esquema de colores coherente (centros fijos o colores opuestos deducidos);
* esquinas: las 8 piezas una vez cada una, suma de orientaciones ≡ 0 (mod 3);
* N impar: aristas centrales una vez cada una, suma de volteos par y
  paridad(esquinas) = paridad(aristas centrales);
* wings: cada órbita contiene sus 24 piezas exactamente una vez;
* centros: cada órbita contiene 4 pegatinas de cada color.

Estas son exactamente las restricciones conocidas del grupo del cubo N×N×N
(fórmulas de Hoey); el solucionador por etapas construye una solución para
todo estado que las cumple.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .cube_moves import MovesLike, get_engine, parse_moves
from .cube_pieces import (
    InvalidCubeState,
    detect_scheme,
    get_piece_model,
    permutation_parity,
    read_corners,
    read_midges,
    read_wing_orbit,
)
from .cube_state import CubeState


@dataclass
class ValidationReport:
    valid: bool
    n: int
    errors: List[str] = field(default_factory=list)
    scheme: Optional[List[int]] = None
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"valid": self.valid, "n": self.n, "errors": list(self.errors),
                "scheme": self.scheme, "details": dict(self.details)}

    def raise_if_invalid(self) -> None:
        if not self.valid:
            raise InvalidCubeState("; ".join(self.errors) or "estado no válido")


def is_solved(state: CubeState) -> bool:
    """Las seis caras son uniformes (cualquier orientación global)."""
    return state.is_solved()


def _validate_n1(state: CubeState) -> ValidationReport:
    from .cube_moves import Move

    rep = ValidationReport(True, 1)
    target = state.data.reshape(-1)
    probe = CubeState(1)
    eng = get_engine(1)
    for a in range(4):
        for b in range(4):
            for c in range(4):
                if np.array_equal(probe.data.reshape(-1), target):
                    return rep
                eng.apply_move(probe.data, Move("F", 1, 1, 1))
            eng.apply_move(probe.data, Move("U", 1, 1, 1))
        eng.apply_move(probe.data, Move("R", 1, 1, 1))
    rep.valid = False
    rep.errors.append("los 6 colores no forman una orientación válida del cubo 1x1x1")
    return rep


def validate_state(state: CubeState) -> ValidationReport:
    """Comprueba que el estado es alcanzable desde un cubo resuelto."""
    n = state.n
    if state.data.shape != (6, n, n):
        return ValidationReport(False, n, ["forma de datos incorrecta"])
    counts = state.color_counts()
    rep = ValidationReport(True, n, details={"color_counts": counts.tolist()})
    if counts.size != 6 or np.any(counts != n * n):
        rep.valid = False
        rep.errors.append(f"cada color debe aparecer {n * n} veces; recuento={counts.tolist()}")
        return rep
    if n == 1:
        return _validate_n1(state)
    model = get_piece_model(n)
    flat = state.data.reshape(-1)
    try:
        scheme = detect_scheme(flat, model)
    except InvalidCubeState as exc:
        rep.valid = False
        rep.errors.append(str(exc))
        return rep
    rep.scheme = scheme.tolist()
    # Coherencia de opuestos para N impar.
    if model.fixed_centers is not None:
        try:
            from .cube_pieces import opposite_colors_from_corners

            opp = opposite_colors_from_corners(flat, model)
            from .cube_geometry import OPPOSITE

            for f in range(6):
                if opp[int(scheme[f])] != int(scheme[OPPOSITE[f]]):
                    raise InvalidCubeState("los centros fijos no son coherentes con las esquinas")
        except InvalidCubeState as exc:
            rep.valid = False
            rep.errors.append(str(exc))
            return rep
    try:
        cp, co = read_corners(flat, model, scheme)
    except InvalidCubeState as exc:
        rep.valid = False
        rep.errors.append(str(exc))
        return rep
    if sorted(cp) != list(range(8)):
        rep.valid = False
        rep.errors.append("hay esquinas repetidas o ausentes")
    elif sum(co) % 3:
        rep.valid = False
        rep.errors.append("una esquina está girada (suma de orientaciones no divisible por 3)")
    rep.details["corner_parity"] = permutation_parity(cp) if sorted(cp) == list(range(8)) else None
    if model.midge_slots is not None:
        try:
            ep, eo = read_midges(flat, model, scheme)
            if sorted(ep) != list(range(12)):
                rep.valid = False
                rep.errors.append("hay aristas centrales repetidas o ausentes")
            else:
                if sum(eo) % 2:
                    rep.valid = False
                    rep.errors.append("una arista central está volteada (suma de volteos impar)")
                if rep.details["corner_parity"] is not None and \
                        permutation_parity(ep) != rep.details["corner_parity"]:
                    rep.valid = False
                    rep.errors.append("paridad imposible: esquinas y aristas centrales no coinciden")
        except InvalidCubeState as exc:
            rep.valid = False
            rep.errors.append(str(exc))
    wing_parities = []
    for orbit in model.wing_orbits:
        try:
            perm = read_wing_orbit(flat, model, scheme, orbit)
        except InvalidCubeState as exc:
            rep.valid = False
            rep.errors.append(str(exc))
            continue
        if sorted(perm) != list(range(24)):
            rep.valid = False
            rep.errors.append(f"órbita de wings k={orbit.k}: piezas repetidas o ausentes")
        else:
            wing_parities.append(permutation_parity(perm))
    rep.details["wing_parities"] = wing_parities
    for orbit in model.center_orbits:
        cnt = np.bincount(flat[list(orbit.slots)], minlength=6)
        if np.any(cnt != 4):
            rep.valid = False
            rep.errors.append(f"órbita de centros {orbit.rep}: recuento de colores {cnt.tolist()}")
    return rep


@dataclass
class VerificationResult:
    solved: bool
    moves_applied: int
    duration_s: float
    final_state: Optional[CubeState] = None
    error: Optional[str] = None

    def to_dict(self) -> dict:
        return {"solved": self.solved, "moves_applied": self.moves_applied,
                "duration_s": self.duration_s, "error": self.error}


def verify_solution(state: CubeState, moves: MovesLike, token=None, keep_state: bool = False) -> VerificationResult:
    """Aplica ``moves`` a una **copia** de ``state`` y comprueba si queda resuelto."""
    t0 = time.perf_counter()
    work = state.copy()
    try:
        parsed = parse_moves(moves, state.n)
        get_engine(state.n).apply_sequence(work.data, parsed, token=token)
    except Exception as exc:  # noqa: BLE001 - se informa del error
        return VerificationResult(False, 0, time.perf_counter() - t0, None, f"{type(exc).__name__}: {exc}")
    return VerificationResult(work.is_solved(), len(parsed), time.perf_counter() - t0,
                              work if keep_state else None)


def states_equal(a: CubeState, b: CubeState) -> bool:
    return a == b
