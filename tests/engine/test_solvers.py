import random

import numpy as np
import pytest

from rubik_engine import (
    CancellationToken,
    CubeState,
    InvalidCubeState,
    OperationCancelled,
    SolveContext,
    Solver,
    SolveResult,
    TimeLimitExceeded,
    available_solvers,
    generate_scramble,
    get_solver,
    register_solver,
    run_solver,
    verify_solution,
)
from rubik_engine.cube_moves import Move
from rubik_engine.orbit_solver import SlotUniverse, measure_pure_cycle
from rubik_engine.cube_moves import get_engine
from rubik_engine.cube_pieces import get_piece_model
from rubik_engine.solver_interface import UnsupportedSize


def scrambled(n, seed, kind="wca"):
    return CubeState(n).apply(generate_scramble(n, seed=seed, kind=kind).moves)


def test_registry_contains_builtin_solvers():
    names = available_solvers()
    for n in ("reference", "optimal-2x2", "kociemba", "staged-commutator"):
        assert n in names
        info = get_solver(n).info()
        assert info.limitations  # toda estrategia documenta sus limitaciones


def test_2x2_optimal():
    solver = get_solver("optimal-2x2")
    for seed in range(15):
        st = scrambled(2, seed)
        res = run_solver(solver, st)
        assert res.verified
        assert res.move_count <= 11
    # Distancia exacta conocida: R U R' U' necesita 4 (no hay solución más corta).
    st = CubeState(2).apply("R U R' U'")
    assert run_solver(solver, st).move_count == 4
    st = CubeState(2).apply("R")
    assert run_solver(solver, st).move_count == 1


def test_2x2_any_orientation():
    st = CubeState(2).apply("R U F' x y2")
    assert run_solver(get_solver("optimal-2x2"), st).verified


def test_kociemba():
    solver = get_solver("kociemba")
    for seed in range(4):
        st = scrambled(3, seed)
        res = run_solver(solver, st, SolveContext(options={"improve_time": 0.3}))
        assert res.verified and res.move_count <= 26
    # Centros desplazados (orientación global distinta).
    st = scrambled(3, 9).apply("x y")
    assert run_solver(solver, st, SolveContext(options={"improve_time": 0.2})).verified
    assert run_solver(solver, CubeState(3)).move_count == 0


def test_kociemba_rejects_invalid():
    st = CubeState(3)
    flat = st.data.reshape(-1)
    flat[5], flat[10] = flat[10], flat[5]  # arista volteada
    with pytest.raises(InvalidCubeState):
        run_solver(get_solver("kociemba"), st)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7, 8, 9])
def test_staged_solver_many_sizes(n):
    solver = get_solver("staged-commutator")
    for seed in range(2):
        for kind in ("wca", "layers"):
            st = scrambled(n, seed, kind)
            res = run_solver(solver, st)
            assert res.verified, (n, seed, kind)
            assert verify_solution(st, res.moves).solved


def test_staged_solver_handles_wing_parity_and_orientation():
    # Una única wing intercambiada (parity en 4x4) y orientación global rotada.
    st = CubeState(4)
    m = get_piece_model(4)
    (a1, b1), (a2, b2) = m.wing_orbits[0].slots[0], m.wing_orbits[0].slots[7]
    flat = st.data.reshape(-1)
    flat[[a1, a2]] = flat[[a2, a1]]
    flat[[b1, b2]] = flat[[b2, b1]]
    st.apply("y x'")
    res = run_solver(get_solver("staged-commutator"), st)
    assert res.verified


def test_staged_solver_rejects_invalid_state():
    st = CubeState(5)
    m = get_piece_model(5)
    a, b = m.midge_slots[2]
    flat = st.data.reshape(-1)
    flat[[a, b]] = flat[[b, a]]
    with pytest.raises(InvalidCubeState):
        run_solver(get_solver("staged-commutator"), st)


def test_reference_dispatch():
    ref = get_solver("reference")
    assert ref.strategy_for(2).name == "optimal-2x2"
    assert ref.strategy_for(3).name == "kociemba"
    assert ref.strategy_for(10).name == "staged-commutator"
    assert run_solver(ref, CubeState(1).apply("x y")).verified
    res = run_solver(ref, scrambled(4, 1))
    assert res.verified and res.solver == "reference/staged-commutator"


def test_pure_cycles_are_measured_not_assumed():
    n = 5
    eng = get_engine(n)
    m = get_piece_model(n)
    uni = SlotUniverse(m.wing_orbits[0].slots)
    X = Move("R", n - 1, n - 1, 1)
    base = [X, Move("U"), Move("R"), Move("U", 1, 1, 3), X.inverse(), Move("U"), Move("R", 1, 1, 3),
            Move("U", 1, 1, 3)]
    assert measure_pure_cycle(eng, uni, base) is not None
    # Una secuencia que no es un 3-ciclo puro se rechaza.
    assert measure_pure_cycle(eng, uni, [Move("R"), Move("U")]) is None


def test_cancellation_and_time_limit():
    st = scrambled(12, 1, "layers")
    token = CancellationToken()
    token.cancel()
    with pytest.raises(OperationCancelled):
        run_solver(get_solver("staged-commutator"), st, SolveContext(token=token))
    with pytest.raises(TimeLimitExceeded):
        run_solver(get_solver("staged-commutator"), st, SolveContext(token=CancellationToken(0.01)))


def test_unsupported_size():
    with pytest.raises(UnsupportedSize):
        run_solver(get_solver("kociemba"), CubeState(4))


def test_custom_solver_can_be_registered_and_is_verified():
    class LiarSolver(Solver):
        name = "liar"
        limitations = "devuelve una secuencia vacía; sirve para probar la verificación"

        def solve(self, state, context):
            return SolveResult(self.name, state.n, [])

    register_solver("liar-test", LiarSolver, replace=True)
    res = run_solver(get_solver("liar-test"), scrambled(3, 1))
    assert res.verified is False  # nunca se declara resuelto sin comprobarlo


def test_solver_receives_only_a_copy_of_the_state():
    seen = {}

    class SpySolver(Solver):
        name = "spy"
        limitations = "prueba"

        def solve(self, state, context):
            seen["type"] = type(state)
            seen["attrs"] = set(state.__slots__)
            state.data[:] = 0  # modificar la copia no debe afectar al original
            return SolveResult(self.name, state.n, [])

    st = scrambled(3, 2)
    before = st.copy()
    run_solver(SpySolver(), st)
    assert seen["type"] is CubeState and seen["attrs"] == {"n", "data"}
    assert st == before
