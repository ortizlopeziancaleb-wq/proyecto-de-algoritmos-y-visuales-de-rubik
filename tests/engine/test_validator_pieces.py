import numpy as np
import pytest

from rubik_engine import CubeState, generate_scramble, validate_state, verify_solution
from rubik_engine.cube_pieces import (
    EDGE_FACELETS,
    detect_scheme,
    edge_slot,
    get_piece_model,
    permutation_parity,
    read_corners,
    read_midges,
)
from rubik_engine.cubie import IDENTITY, basic_moves


def test_piece_model_counts():
    for n in range(2, 10):
        m = get_piece_model(n)
        assert len(m.corner_slots) == 8
        assert len(m.wing_orbits) == (n - 2) // 2
        assert all(len(o.slots) == 24 for o in m.wing_orbits)
        center_stickers = sum(len(o.slots) for o in m.center_orbits) + (6 if n % 2 else 0)
        assert center_stickers == 6 * (n - 2) ** 2
        everything = set()
        for s in m.corner_slots:
            everything.update(s)
        for o in m.wing_orbits:
            for s in o.slots:
                everything.update(s)
        for o in m.center_orbits:
            everything.update(o.slots)
        if m.midge_slots:
            for s in m.midge_slots:
                everything.update(s)
            everything.update(m.fixed_centers)
        assert everything == set(range(6 * n * n))  # partición completa de pegatinas


def test_edge_partner_matches_kociemba_table():
    for e, (_, (f2, r2, c2)) in enumerate(EDGE_FACELETS):
        assert edge_slot(3, e, 1)[1] == f2 * 9 + r2 * 3 + c2


def test_cubie_moves_match_published_kociemba_tables():
    # Tablas publicadas por Kociemba (convención "reemplazado por").
    U, R, F, D, L, B = basic_moves()
    assert U.cp == (3, 0, 1, 2, 4, 5, 6, 7) and U.co == (0,) * 8
    assert R.cp == (4, 1, 2, 0, 7, 5, 6, 3) and R.co == (2, 0, 0, 1, 1, 0, 0, 2)
    assert F.cp == (1, 5, 2, 3, 0, 4, 6, 7) and F.co == (1, 2, 0, 0, 2, 1, 0, 0)
    assert F.eo == (0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0)
    assert R.ep == (8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0)
    assert B.eo == (0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1)
    assert L.cp == (0, 2, 6, 3, 4, 1, 5, 7)
    assert D.ep == (0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11)
    for m in (U, R, F, D, L, B):
        p = m
        for _ in range(3):
            p = p * m
        assert p == IDENTITY or (p.cp, p.co, p.ep, p.eo) == (IDENTITY.cp, IDENTITY.co, IDENTITY.ep, IDENTITY.eo)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7])
def test_scrambled_states_are_valid(n):
    for seed in range(5):
        st = CubeState(n).apply(generate_scramble(n, seed=seed, kind="layers").moves)
        rep = validate_state(st)
        assert rep.valid, rep.errors
        st.apply("x y2 z'")  # orientación global arbitraria
        assert validate_state(st).valid


def _swap(st, a, b):
    flat = st.data.reshape(-1)
    flat[a], flat[b] = flat[b].copy(), flat[a].copy()


def test_invalid_states_detected():
    # Esquina girada.
    st = CubeState(3)
    m = get_piece_model(3)
    s = m.corner_slots[0]
    flat = st.data.reshape(-1)
    flat[list(s)] = flat[[s[1], s[2], s[0]]]
    rep = validate_state(st)
    assert not rep.valid and any("girada" in e for e in rep.errors)
    # Arista volteada.
    st = CubeState(3)
    a, b = m.midge_slots[0]
    _swap(st, a, b)
    rep = validate_state(st)
    assert not rep.valid and any("volteada" in e for e in rep.errors)
    # Dos aristas intercambiadas (paridad).
    st = CubeState(3)
    (a1, b1), (a2, b2) = m.midge_slots[0], m.midge_slots[1]
    _swap(st, a1, a2)
    _swap(st, b1, b2)
    rep = validate_state(st)
    assert not rep.valid and any("paridad" in e for e in rep.errors)
    # Recuento de colores incorrecto.
    st = CubeState(3)
    st.set_sticker("U", 0, 0, "D")
    assert not validate_state(st).valid
    # Centros fijos imposibles.
    st = CubeState(3)
    _swap(st, 4, 9 + 4)
    assert not validate_state(st).valid


def test_wing_swap_is_legal_on_even_cube_but_midge_swap_is_not_on_odd():
    # En un 4x4 intercambiar dos wings de la misma órbita es un estado legal.
    st = CubeState(4)
    m = get_piece_model(4)
    o = m.wing_orbits[0]
    (a1, b1), (a2, b2) = o.slots[0], o.slots[5]
    _swap(st, a1, a2)
    _swap(st, b1, b2)
    rep = validate_state(st)
    assert rep.valid, rep.errors
    assert rep.details["wing_parities"] == [1]
    # En un 5x5 intercambiar dos aristas centrales no lo es.
    st = CubeState(5)
    m = get_piece_model(5)
    (a1, b1), (a2, b2) = m.midge_slots[0], m.midge_slots[3]
    _swap(st, a1, a2)
    _swap(st, b1, b2)
    assert not validate_state(st).valid


def test_center_orbit_count_violation():
    st = CubeState(4)
    m = get_piece_model(4)
    o = m.center_orbits[0]
    # Mueve un color de una órbita de centros a una wing (recuentos globales intactos).
    w = m.wing_orbits[0].slots[0][1]  # pegatina de la cara R (otro color)
    _swap(st, o.slots[0], w)
    assert not validate_state(st).valid


def test_scheme_detection_even_and_odd():
    st = CubeState(4).apply("x y")
    scheme = detect_scheme(st.data.reshape(-1), get_piece_model(4))
    assert sorted(scheme.tolist()) == list(range(6))
    st = CubeState(3).apply("x")
    scheme = detect_scheme(st.data.reshape(-1), get_piece_model(3))
    assert scheme.tolist() == [2, 1, 3, 5, 4, 0]


def test_verify_solution():
    st = CubeState(3).apply("R U")
    assert verify_solution(st, "U' R'").solved
    assert not verify_solution(st, "U R").solved
    res = verify_solution(st, "Q")
    assert not res.solved and res.error


def test_parity_helper():
    assert permutation_parity([0, 1, 2]) == 0
    assert permutation_parity([1, 0, 2]) == 1
    assert permutation_parity([1, 2, 0]) == 0
