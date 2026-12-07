"""Fases 1, 2 y 4: generación, memoria, mezclas y pasarela de agentes."""

import json

import pytest

from rubik_engine import CubeState, invert_moves, parse_moves
from rubik_engine.cube_moves import apply_moves
from rubik_lab.agents.gateway import PROTOCOL_NAME, AgentGateway, LimitReached
from rubik_lab.core.control import ExecutionControl
from rubik_lab.lab import Laboratory, ResourceRiskError
from rubik_lab.rubik.environment import RubikEnvironment
from rubik_lab.rubik.generator import (
    PRESET_SIZES,
    ScrambleConfig,
    estimate_scramble_cost,
    plan_cube,
    recommended_scramble_length,
)
from rubik_engine.resources import ResourceLimits


# ------------------------------------------------------------ fase 1/4: plan
@pytest.mark.parametrize("n", [2, 3, 10, 100])
def test_plan_small_cubes_ok(n):
    plan = plan_cube(n)
    assert plan.allowed and plan.risk == "ok"
    assert plan.state_bytes == 6 * n * n


def test_plan_monotonic_and_presets():
    sizes = [2, 10, 100, 1000, 3000]
    totals = [plan_cube(n).total_bytes for n in sizes]
    assert totals == sorted(totals)
    assert 2 in PRESET_SIZES and 3 in PRESET_SIZES and max(PRESET_SIZES) >= 1000


def test_plan_impossible_under_small_budget():
    limits = ResourceLimits(max_memory_bytes=1 << 20)
    plan = plan_cube(2000, limits)
    assert plan.risk == "impossible" and not plan.allowed
    lab = Laboratory(limits=limits)
    with pytest.raises(ResourceRiskError):
        lab.create_cube(2000, accept_risk=True)  # imposible: ni aceptando el riesgo


def test_plan_warning_requires_confirmation():
    limits = ResourceLimits(max_memory_bytes=64 << 30)
    plan = plan_cube(7000, limits)  # ~294 MB de estado
    assert plan.risk in ("warning", "danger")
    lab = Laboratory(limits=limits)
    with pytest.raises(ResourceRiskError):
        lab.create_cube(7000)  # sin confirmar no se reserva memoria


def test_plan_rejects_invalid_dimension():
    with pytest.raises(ValueError):
        plan_cube(0)


# --------------------------------------------------- fase 1: generación 2/3
@pytest.mark.parametrize("n", [2, 3])
def test_generate_solved_cube(lab, n):
    env = lab.create_cube(n)
    assert env.n == n and env.is_solved()
    assert len(env.observe()) == 6 * n * n


# -------------------------------------------------------- fase 2: mezclas
def test_scramble_reproducible_and_valid(lab):
    lab.create_cube(4)
    r1 = lab.scramble(ScrambleConfig(40, 123, "wca"))
    s1 = lab.env.observe()
    r2 = lab.scramble(ScrambleConfig(40, 123, "wca"))
    assert r1["moves"] == r2["moves"] and lab.env.observe() == s1
    assert r1["length"] == 40 and not lab.env.is_solved()
    # La secuencia registrada reproduce el estado con el motor.
    ref = CubeState.solved(4)
    apply_moves(ref, r1["moves"])
    assert ref.to_facelets() == s1
    # Y su inversa lo devuelve al estado resuelto.
    apply_moves(ref, invert_moves(parse_moves(r1["moves"], 4)))
    assert ref.is_solved()


def test_repeat_last_scramble(lab):
    lab.create_cube(3)
    rec = lab.scramble(ScrambleConfig(None, None, "outer"))
    state = lab.env.observe()
    lab.apply_manual("R U")
    rec2 = lab.repeat_last_scramble()
    assert rec2["moves"] == rec["moves"] and lab.env.observe() == state


@pytest.mark.parametrize("kind", ["wca", "outer", "layers"])
def test_scramble_kinds(kind):
    env = RubikEnvironment(5)
    rec = env.scramble(ScrambleConfig(30, 9, kind))
    assert rec["kind"] == kind and len(rec["moves"].split()) == 30


def test_scramble_config_validation():
    with pytest.raises(ValueError):
        ScrambleConfig(-1).validate()
    with pytest.raises(ValueError):
        ScrambleConfig(10, None, "nope").validate()
    assert recommended_scramble_length(3) == 25
    assert estimate_scramble_cost(100, ScrambleConfig())["moves"] > 0


def test_reset_returns_to_scrambled_state(lab):
    lab.create_cube(3)
    lab.scramble(ScrambleConfig(20, 1))
    s = lab.env.observe()
    lab.apply_manual("R U R'")
    lab.reset_trial_state()
    assert lab.env.observe() == s


# ------------------------------------------- fase 5: pasarela de agentes
@pytest.fixture
def gw():
    env = RubikEnvironment(3)
    env.scramble(ScrambleConfig(25, 4))
    c = ExecutionControl()
    c.start()
    return AgentGateway(env, c)


def test_scramble_is_never_exposed(gw):
    secret = gw.env.scramble_record["moves"]
    hello = gw.handle({"cmd": "hello"})
    assert hello["ok"] and hello["result"]["protocol"] == PROTOCOL_NAME
    texts = [json.dumps(gw.handle({"cmd": c})) for c in ("hello", "dimensions", "get_state", "legal_moves", "stats")]
    for t in texts:
        assert secret not in t
        assert "scramble" not in t.lower() and "seed" not in t.lower()
    # No hay ningún comando para pedir la mezcla o la solución.
    for cmd in ("scramble", "get_scramble", "solution", "solve", "inverse"):
        r = gw.handle({"cmd": cmd})
        assert not r["ok"]


def test_gateway_queries(gw):
    assert gw.handle({"cmd": "dimensions"})["result"]["n"] == 3
    st = gw.handle({"cmd": "get_state", "format": "facelets"})["result"]["state"]
    assert len(st) == 54
    faces = gw.handle({"cmd": "get_state", "format": "faces"})["result"]["state"]
    assert set(faces) == set("URFDLB")
    lm = gw.handle({"cmd": "legal_moves", "enumerate": True})["result"]
    assert "R" in lm["moves"] and "U'" in lm["moves"]
    assert gw.handle({"cmd": "is_solved"})["result"]["solved"] is False


def test_gateway_invalid_move_reported_and_counted(gw):
    before = gw.env.observe()
    r = gw.handle({"cmd": "apply_move", "move": "Q"})
    assert not r["ok"] and r["error"]["type"] == "InvalidMove"
    assert gw.metrics.invalid_moves == 1 and gw.env.observe() == before


def test_gateway_batch_is_atomic(gw):
    before = gw.env.observe()
    r = gw.handle({"cmd": "apply_moves", "moves": ["R", "U", "bad", "F"]})
    assert not r["ok"] and gw.env.observe() == before and gw.metrics.moves == 0
    r = gw.handle({"cmd": "apply_moves", "moves": "R U R' U'", "id": 7})
    assert r["ok"] and r["id"] == 7 and r["result"]["applied"] == 4 and gw.metrics.moves == 4


def test_gateway_bad_requests(gw):
    assert gw.handle([1, 2])["error"]["type"] == "ValueError"
    assert gw.handle({"cmd": "apply_move"})["error"]["type"] == "BadRequest"
    assert gw.handle({"cmd": "get_state", "format": "xml"})["ok"] is False


def test_gateway_move_limit(gw):
    gw.max_moves = 3
    assert gw.apply_moves("R U").applied == 2
    with pytest.raises(LimitReached):
        gw.apply_moves("R U")
    assert gw.control.stopped


def test_gateway_time_limit(gw):
    gw.time_limit_s = 0.0
    import time

    time.sleep(0.01)
    with pytest.raises(LimitReached):
        gw.apply_move("R")


def test_gateway_solve_detected_by_lab(gw):
    inv = gw.env.inverse_scramble()  # aquí lo usa la prueba, no el agente
    r = gw.apply_moves(inv)
    assert r.solved and gw.env.is_solved()


def test_gateway_max_batch(gw):
    gw.max_batch = 2
    r = gw.apply_moves("R U F")
    assert r.invalid == 1 and r.applied == 0


# ---------------------------------------------------- fase 4: cubos grandes
def test_large_cube_environment_and_sampling():
    env = RubikEnvironment(1000)
    assert env.state_bytes == 6_000_000
    env.scramble(ScrambleConfig(20, 3, "layers"))
    sample = env.sample_faces(256)
    assert sample.shape == (6, 256, 256)
    full = env.observe("array")
    # El muestreo incluye siempre la primera y la última fila/columna.
    assert (sample[:, 0, 0] == full[:, 0, 0]).all()
    assert (sample[:, -1, -1] == full[:, -1, -1]).all()
    res = env.step("500R 1000U2 3-700F")
    assert res.applied == 3 and not res.invalid
