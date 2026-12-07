"""Núcleo genérico: control de ejecución, eventos, métricas y resultados."""

import threading
import time

import pytest

from rubik_lab.core.control import ExecutionControl, RunState, TrialRunner, TrialStopped
from rubik_lab.core.metrics import TrialMetrics, human_bytes
from rubik_lab.core.results import ResultsStore, compare, make_condition_key
from rubik_lab.rubik.environment import RubikEnvironment

from lab_helpers import wait_until


def test_checkpoint_runs_when_running():
    c = ExecutionControl()
    c.start()
    c.checkpoint()  # no bloquea


def test_pause_blocks_and_resume_releases():
    c = ExecutionControl()
    c.start(paused=True)
    passed = []

    def worker():
        c.checkpoint()
        passed.append(1)

    t = threading.Thread(target=worker)
    t.start()
    time.sleep(0.2)
    assert passed == []
    c.resume()
    t.join(2)
    assert passed == [1]
    assert c.paused_time() >= 0.15


def test_step_budget_counts_actions():
    c = ExecutionControl()
    c.start(paused=True)
    count = []

    def worker():
        try:
            while True:
                c.checkpoint()
                count.append(1)
        except TrialStopped:
            pass

    t = threading.Thread(target=worker)
    t.start()
    c.step(3)
    assert wait_until(lambda: len(count) == 3, 2)
    time.sleep(0.2)
    assert len(count) == 3  # vuelve a quedar en pausa
    c.stop()
    t.join(2)
    assert not t.is_alive()


def test_stop_raises_in_checkpoint():
    c = ExecutionControl()
    c.start()
    c.stop("prueba")
    with pytest.raises(TrialStopped):
        c.checkpoint()
    assert c.stopped and c.stop_reason == "prueba"


def test_trial_runner_reports_result():
    out = {}
    r = TrialRunner(lambda control: 42, lambda res, err: out.update(res=res, err=err))
    r.start()
    assert r.join(2)
    assert out == {"res": 42, "err": None}
    assert r.control.state == RunState.FINISHED


def test_environment_events_and_version():
    env = RubikEnvironment(3)
    v0 = env.version
    res = env.step("R U")
    assert res.applied == 2 and not res.invalid and not res.solved
    evs = env.events_since(0)
    assert [e.action for e in evs] == ["R", "U"]
    assert env.version == v0 + 2
    assert env.events_since(evs[-1].seq) == []


def test_environment_invalid_step_is_atomic():
    env = RubikEnvironment(3)
    before = env.observe()
    res = env.step("R U Q")
    assert res.invalid == 1 and res.applied == 0 and res.error
    assert env.observe() == before
    assert env.events_since(0) == []


def test_events_lost_detected():
    env = RubikEnvironment(2)
    env.max_events = 10
    for _ in range(30):
        env.step("R")
    with pytest.raises(LookupError):
        env.events_since(0)


def test_metrics_snapshot_and_rates():
    m = TrialMetrics(participant_name="x", n=3)
    m.begin()
    m.add_moves(10)
    m.add_invalid(2)
    time.sleep(0.05)
    m.end("solved", True)
    s = m.snapshot()
    assert s["moves"] == 10 and s["invalid_moves"] == 2 and s["status"] == "solved"
    assert s["moves_per_second"] > 0
    assert m.to_record()["verified"] is True
    assert human_bytes(1536) == "1.5 KiB"


def test_results_store_roundtrip_and_compare(tmp_path):
    st = ResultsStore(tmp_path / "r.jsonl")
    key = make_condition_key("rubik", 3, 1, 25, "wca")
    st.append({"condition_key": key, "participant_name": "a", "mode": "real", "n": 3, "status": "solved",
               "verified": True, "moves": 20, "active_time_s": 1.0, "moves_per_second": 20})
    st.append({"condition_key": key, "participant_name": "a", "mode": "real", "n": 3, "status": "unsolved",
               "verified": False, "moves": 50, "active_time_s": 2.0, "moves_per_second": 25})
    st.append({"condition_key": key, "participant_name": "b", "mode": "agent", "n": 3, "status": "solved",
               "verified": False, "moves": 5, "active_time_s": 1.0, "moves_per_second": 5})
    recs = st.load()
    assert len(recs) == 3
    rows = {r["participant_name"]: r for r in compare(recs)}
    assert rows["a"]["trials"] == 2 and rows["a"]["solved"] == 1 and rows["a"]["mean_moves"] == 20
    # "solved" sin verificación del laboratorio no cuenta.
    assert rows["b"]["solved"] == 0
    assert st.filter(recs, participant_name="b")[0]["moves"] == 5
    st.clear()
    assert st.load() == []


def test_results_store_skips_corrupt_lines(tmp_path):
    p = tmp_path / "r.jsonl"
    p.write_text('{"a": 1}\nno-json\n{"a": 2}\n', encoding="utf-8")
    assert [r["a"] for r in ResultsStore(p).load()] == [1, 2]
