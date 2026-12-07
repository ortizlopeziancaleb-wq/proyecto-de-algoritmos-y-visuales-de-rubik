import json
import subprocess
import sys

import pytest

from rubik_engine import Cube, CubeState, RubikEngine, ResourceLimitError, Scrambler, estimate_resources
from rubik_engine.benchmark import BenchmarkConfig, records_to_csv, records_to_json, run_benchmark, summarize
from rubik_engine.cube_scrambler import default_scramble_length
from rubik_engine.evaluation import run_real_mode, run_reference_mode
from rubik_engine.main import main


# ------------------------------------------------------------------ mezclas
def test_scrambles_are_reproducible():
    for kind in ("wca", "outer", "layers"):
        a = Scrambler(7).generate(5, 30, kind)
        b = Scrambler(7).generate(5, 30, kind)
        assert str(a) == str(b) and len(a) == 30
    assert str(Scrambler(1).generate(3)) != str(Scrambler(2).generate(3))
    assert len(Scrambler(1).generate(4)) == default_scramble_length(4) == 40


def test_scramble_has_no_consecutive_same_face():
    sc = Scrambler(3).generate(3, 500)
    for a, b in zip(sc.moves, sc.moves[1:]):
        assert a.face != b.face


def test_scramble_inverse_restores():
    for n in (2, 3, 4, 7):
        sc = Scrambler(n).generate(n)
        st = CubeState(n).apply(sc.moves)
        assert not st.is_solved()
        st.apply(sc.inverse())
        assert st == CubeState(n)


# ---------------------------------------------------------------- evaluación
@pytest.mark.parametrize("n", [1, 2, 3, 5, 10, 50])
def test_reference_mode(n):
    rep = run_reference_mode(n, seed=3)
    assert rep.recovered_original
    assert rep.is_solver_result is False


@pytest.mark.parametrize("n", [2, 4])
def test_real_mode(n):
    rep = run_real_mode(n, seed=11)
    assert rep.status == "solved" and rep.solved and rep.is_solver_result


def test_real_mode_timeout_is_reported_not_faked():
    rep = run_real_mode(15, seed=1, kind="layers", time_limit_s=0.05)
    assert rep.status == "timeout" and not rep.solved


# ---------------------------------------------------------------- benchmark
def test_benchmark_in_process_and_isolated():
    cfg = BenchmarkConfig(sizes=[2, 3], trials=1, modes=["real", "reference"], isolate=False,
                          solver_options={"improve_time": 0.1})
    recs = run_benchmark(cfg)
    assert len(recs) == 4 and all(r.status == "ok" and r.validated for r in recs)
    assert json.loads(records_to_json(recs))[0]["n"] == 2
    assert records_to_csv(recs).splitlines()[0].startswith("n,mode")
    assert summarize(recs)[0]["ok"] == 1
    cfg = BenchmarkConfig(sizes=[2], trials=1, isolate=True, timeout_s=60)
    rec = run_benchmark(cfg)[0]
    assert rec.status == "ok" and rec.peak_rss_bytes


def test_benchmark_hard_timeout_kills_subprocess():
    cfg = BenchmarkConfig(sizes=[25], trials=1, isolate=True, timeout_s=0.5, scramble_kind="layers")
    rec = run_benchmark(cfg)[0]
    assert rec.status == "timeout" and not rec.validated


def test_benchmark_records_resource_errors():
    from rubik_engine.resources import ResourceLimits, set_default_limits, get_default_limits

    old = get_default_limits()
    set_default_limits(ResourceLimits(max_memory_bytes=10_000))
    try:
        rec = run_benchmark(BenchmarkConfig(sizes=[100], trials=1, isolate=False))[0]
    finally:
        set_default_limits(old)
    assert rec.status == "memory" and "ResourceLimitError" in rec.error


# ------------------------------------------------------------------ API
def test_cube_api():
    c = Cube(4)
    c.scramble(seed=4)
    assert not c.is_solved()
    assert c.reference_check()["recovered_original"]
    res = c.solve(apply=True)
    assert res.verified and c.is_solved()
    st = c.statistics()
    assert st["solves_verified"] == 1 and st["scrambles"] == 1
    with pytest.raises(Exception):
        c.apply("Q")
    assert c.statistics()["invalid_moves"] == 1


def test_estimate_resources():
    e = estimate_resources(1000)
    assert e["state_bytes"] == 6_000_000 and e["fits"]
    assert not estimate_resources(10**6)["fits"]


def test_json_protocol():
    eng = RubikEngine()
    r = eng.handle({"id": 1, "cmd": "create", "n": 3})
    assert r["ok"] and r["id"] == 1
    cid = r["result"]["cube_id"]
    r = eng.handle({"cmd": "scramble", "cube_id": cid, "seed": 3})
    assert r["ok"] and "moves" not in r["result"]  # la mezcla queda oculta por defecto
    assert eng.handle({"cmd": "is_solved", "cube_id": cid})["result"]["solved"] is False
    r = eng.handle({"cmd": "legal_moves", "cube_id": cid, "enumerate": True, "include_wide": False})
    assert "R'" in r["result"]["moves"]
    r = eng.handle({"cmd": "solve", "cube_id": cid, "apply": True, "options": {"improve_time": 0.1}})
    assert r["ok"] and r["result"]["verified"]
    assert eng.handle({"cmd": "is_solved", "cube_id": cid})["result"]["solved"] is True
    r = eng.handle({"cmd": "apply", "cube_id": cid, "moves": "R U Q"})
    assert not r["ok"] and r["error"]["type"] == "MoveError"
    assert eng.handle({"cmd": "is_solved", "cube_id": cid})["result"]["solved"] is True  # atómico
    assert eng.handle({"cmd": "stats", "cube_id": cid})["result"]["invalid_moves"] == 1
    assert not eng.handle({"cmd": "create", "n": 10**6})["ok"]
    assert not eng.handle({"cmd": "nope"})["ok"]
    assert not eng.handle([1, 2])["ok"]
    assert "solve" in eng.handle({"cmd": "help"})["result"]


def test_cli_commands(capsys):
    assert main(["scramble", "--n", "3", "--seed", "1"]) == 0
    assert main(["apply", "--n", "3", "--moves", "R U R' U'"]) == 0
    assert main(["validate", "--n", "2", "--moves", "R U"]) == 0
    assert main(["solve", "--n", "2", "--random", "--seed", "5"]) == 0
    assert main(["reference", "--n", "6", "--seed", "1"]) == 0
    assert main(["solvers"]) == 0
    assert main(["estimate", "--n", "500", "--json"]) == 0
    assert main(["validate", "--n", "3", "--state", "U" * 54]) == 2
    out = capsys.readouterr().out
    assert "verificado" in out.lower() or "Verificado" in out


def test_cli_serve_subprocess():
    reqs = "\n".join(json.dumps(r) for r in [
        {"id": 1, "cmd": "create", "n": 2},
        {"id": 2, "cmd": "apply", "cube_id": "cube-1", "moves": "R U"},
        {"id": 3, "cmd": "solve", "cube_id": "cube-1", "apply": True},
        {"id": 4, "cmd": "is_solved", "cube_id": "cube-1"},
        {"id": 5, "cmd": "quit"},
    ]) + "\n"
    proc = subprocess.run([sys.executable, "-m", "rubik_engine", "serve"], input=reqs, capture_output=True,
                          text=True, timeout=120)
    lines = [json.loads(l) for l in proc.stdout.splitlines()]
    assert [l["id"] for l in lines] == [1, 2, 3, 4, 5]
    assert lines[3]["result"]["solved"] is True


def test_resource_limit_on_create():
    with pytest.raises(ResourceLimitError):
        Cube(200_000)
