"""Fases 3, 5 y 6: integración de solucionadores, agentes, control y comparación."""

import socket
import sys
import time
from pathlib import Path

import pytest

from rubik_lab.agents.participants import PolicyAgent, RandomAgent, SubprocessAgent, TcpAgent
from rubik_lab.core.control import RunState
from rubik_lab.core.participant import Participant
from rubik_lab.lab import make_participant
from rubik_lab.rubik.generator import ScrambleConfig
from rubik_lab.rubik.participants import EngineReferenceParticipant, SolverParticipant

from lab_helpers import wait_until

ROOT = Path(__file__).resolve().parents[2]
AGENTS = ROOT / "examples" / "agents"


def _prepared(lab, n=3, seed=11, length=None):
    lab.create_cube(n)
    lab.scramble(ScrambleConfig(length, seed))
    return lab


# ---------------------------------------------- fase 3: solucionadores
@pytest.mark.parametrize("n,solver", [(2, "optimal-2x2"), (3, "kociemba"), (4, "staged-commutator"),
                                      (3, "reference")])
def test_solver_trial_verified_by_lab(lab, n, solver):
    _prepared(lab, n)
    rec = lab.run_trial(SolverParticipant(solver), timeout_s=120)
    assert rec["status"] == "solved" and rec["verified"] is True
    assert rec["is_solver_result"] is True and rec["mode"] == "real"
    assert rec["moves"] > 0 and rec["compute_time_s"] > 0
    assert lab.env.is_solved()
    assert lab.store.load()[-1]["trial_id"] == rec["trial_id"]


def test_solver_receives_state_not_scramble(lab, monkeypatch):
    """El solucionador solo recibe el estado: se espía lo que llega al motor."""
    _prepared(lab, 3)
    seen = {}
    import rubik_lab.rubik.participants as mod

    real = mod.run_solver

    def spy(solver, state, ctx=None, verify=True):
        seen["state"] = state.to_facelets()
        seen["options"] = dict(ctx.options) if ctx else {}
        return real(solver, state, ctx, verify)

    monkeypatch.setattr(mod, "run_solver", spy)
    secret = lab.env.scramble_record["moves"]
    rec = lab.run_trial(SolverParticipant("reference"), timeout_s=60)
    assert rec["status"] == "solved"
    assert secret not in repr(seen) and "scramble" not in repr(seen["options"])


def test_unsupported_solver_size_is_error_not_fake(lab):
    _prepared(lab, 4)
    rec = lab.run_trial(SolverParticipant("kociemba"), timeout_s=30)
    assert rec["status"] == "error" and rec["verified"] is False and rec["error"]


def test_lab_status_ignores_participant_claims(lab):
    """Un agente que declara haber terminado sin resolver queda 'unsolved'."""
    _prepared(lab, 3)

    class Liar(Participant):
        kind = "agent"

        def run(self, gateway, context):
            gateway.apply_move("R")
            gateway.declare_done()

    rec = lab.run_trial(Liar("mentiroso"), timeout_s=10)
    assert rec["status"] == "unsolved" and rec["verified"] is False


def test_reference_mode_is_not_a_solve(lab):
    _prepared(lab, 5, length=40)
    rec = lab.run_trial(EngineReferenceParticipant(), timeout_s=30)
    assert rec["status"] == "engine_ok" and rec["is_solver_result"] is False
    assert rec["mode"] == "reference" and rec["moves"] == 40
    assert lab.env.is_solved()


def test_reference_mode_requires_scramble(lab):
    lab.create_cube(3)
    with pytest.raises(RuntimeError):
        lab.start_trial(EngineReferenceParticipant())


# ------------------------------------------------- control de ejecución
def test_pause_resume_step_stop(lab):
    _prepared(lab, 3, seed=5)
    trial = lab.start_trial(SolverParticipant("reference"), paused=True)
    time.sleep(0.5)  # puede estar calculando, pero no aplica movimientos
    assert trial.metrics.moves == 0
    trial.step(1)
    assert wait_until(lambda: trial.metrics.moves == 1, 60)
    time.sleep(0.3)
    assert trial.metrics.moves == 1  # exactamente un movimiento por paso
    trial.step(2)
    assert wait_until(lambda: trial.metrics.moves == 3, 10)
    trial.resume()
    assert trial.join(30)
    assert trial.record["status"] == "solved"
    assert trial.record["paused_time_s"] > 0.3


def test_stop_interrupts_agent(lab):
    _prepared(lab, 3)
    trial = lab.start_trial(RandomAgent(seed=1, budget=10**9), move_delay_s=0.001)
    assert wait_until(lambda: trial.metrics.moves > 5, 10)
    trial.stop()
    assert trial.join(5)
    assert trial.record["status"] == "stopped"
    assert not trial.running


def test_cannot_start_two_trials(lab):
    _prepared(lab, 3)
    t = lab.start_trial(RandomAgent(seed=1, budget=10**9), move_delay_s=0.01)
    with pytest.raises(RuntimeError):
        lab.start_trial(RandomAgent(seed=2))
    t.stop()
    t.join(5)


def test_move_and_time_limits(lab):
    _prepared(lab, 3)
    rec = lab.run_trial(RandomAgent(seed=1, budget=10**6), max_moves=50, timeout_s=10)
    assert rec["status"] == "limit" and rec["moves"] == 50
    lab.reset_trial_state()
    rec = lab.run_trial(RandomAgent(seed=1, budget=10**9), time_limit_s=0.3, timeout_s=10)
    assert rec["status"] == "timeout"


def test_solver_respects_stop_during_compute(lab):
    _prepared(lab, 12, length=200)
    t = lab.start_trial(SolverParticipant("staged-commutator"))
    time.sleep(0.3)
    t.stop()
    assert t.join(15)
    assert t.record["status"] in ("stopped", "solved")


# -------------------------------------------------------- fase 5: agentes
def test_policy_agent(lab):
    _prepared(lab, 2, seed=3)
    rec = lab.run_trial(PolicyAgent("siempre-R", lambda obs, legal: "R", max_steps=8), timeout_s=10)
    assert rec["moves"] == 8 and rec["status"] in ("solved", "unsolved")


def test_subprocess_random_agent(lab):
    _prepared(lab, 3)
    p = SubprocessAgent([sys.executable, str(AGENTS / "random_agent.py"), "--budget", "40", "--seed", "2"])
    rec = lab.run_trial(p, timeout_s=60)
    assert rec["moves"] == 40 and rec["status"] == "unsolved"
    assert p.returncode == 0
    assert rec["participant_name"] == "subprocess:random_agent.py"


def test_subprocess_engine_agent_solves(lab):
    _prepared(lab, 4)
    p = SubprocessAgent([sys.executable, str(AGENTS / "engine_solver_agent.py")])
    rec = lab.run_trial(p, timeout_s=120)
    assert rec["status"] == "solved" and rec["verified"] is True


def test_subprocess_agent_killed_on_stop(lab, tmp_path):
    script = tmp_path / "slow.py"
    script.write_text("import time\ntime.sleep(60)\n")
    _prepared(lab, 3)
    p = SubprocessAgent([sys.executable, str(script)])
    t = lab.start_trial(p)
    time.sleep(0.5)
    t0 = time.monotonic()
    t.stop()
    assert t.join(10)
    assert time.monotonic() - t0 < 8
    assert t.record["status"] in ("stopped", "unsolved")


def test_subprocess_agent_bad_json(lab, tmp_path):
    script = tmp_path / "bad.py"
    script.write_text(
        "import sys, json\n"
        "print('esto no es json', flush=True)\n"
        "r = json.loads(sys.stdin.readline())\n"
        "sys.stderr.write(r['error']['type'] + '\\n')\n"
        "print(json.dumps({'cmd': 'done'}), flush=True)\n"
        "sys.stdin.readline()\n")
    _prepared(lab, 3)
    p = SubprocessAgent([sys.executable, str(script)])
    rec = lab.run_trial(p, timeout_s=20)
    assert rec["status"] == "unsolved"
    assert any("JSONDecodeError" in line for line in p.stderr_tail)


def _tcp_client(port, lines):
    s = socket.create_connection(("127.0.0.1", port), timeout=10)
    f = s.makefile("r", encoding="utf-8")
    out = []
    for line in lines:
        s.sendall((line + "\n").encode())
        out.append(f.readline())
    s.close()
    return out


def test_tcp_agent_protocol_with_idle_gaps(lab):
    import json

    _prepared(lab, 3)
    p = TcpAgent(port=0)
    t = lab.start_trial(p)
    assert p.ready.wait(5)
    s = socket.create_connection(("127.0.0.1", p.bound_port), timeout=10)
    f = s.makefile("r", encoding="utf-8")

    def call(obj):
        s.sendall((json.dumps(obj) + "\n").encode())
        return json.loads(f.readline())

    assert call({"cmd": "hello"})["ok"]
    time.sleep(0.8)  # varios timeouts de sondeo del servidor sin datos
    assert call({"cmd": "apply_move", "move": "R"})["result"]["applied"] == 1
    time.sleep(0.6)
    assert call({"cmd": "apply_move", "move": "R'"})["ok"]
    call({"cmd": "done"})
    s.close()
    assert t.join(10)
    assert t.record["moves"] == 2


def test_tcp_agent_token(lab):
    import json

    _prepared(lab, 3)
    p = TcpAgent(port=0, token="secreto")
    t = lab.start_trial(p)
    assert p.ready.wait(5)
    resp = _tcp_client(p.bound_port, [json.dumps({"cmd": "hello", "token": "otro"})])
    assert json.loads(resp[0])["error"]["type"] == "Unauthorized"
    assert t.join(10)
    assert t.record["moves"] == 0


def test_tcp_only_listens_on_localhost(lab):
    _prepared(lab, 3)
    p = TcpAgent(port=0, accept_timeout_s=5)
    t = lab.start_trial(p)
    assert p.ready.wait(5)
    t.stop()
    assert t.join(5)
    # La dirección de escucha se fija en el código: 127.0.0.1.
    import inspect

    import rubik_lab.agents.participants as mod

    assert 'srv.bind(("127.0.0.1"' in inspect.getsource(mod.TcpAgent.run)


# ------------------------------------------------ fase 6: comparación
def test_compare_same_conditions(lab):
    parts = [SolverParticipant("reference"), RandomAgent(seed=1, budget=100), EngineReferenceParticipant()]
    recs = lab.compare(parts, 3, ScrambleConfig(None, 99))
    assert len({r["condition_key"] for r in recs}) == 1
    by = {r["participant_name"]: r for r in recs}
    assert by["solver:reference"]["status"] == "solved"
    assert by["random-agent"]["status"] == "unsolved"
    assert by["engine-reference"]["status"] == "engine_ok"
    from rubik_lab.core.results import compare

    rows = {r["participant_name"]: r for r in compare(lab.store.load())}
    assert rows["solver:reference"]["success_rate"] == 1.0
    assert rows["engine-reference"]["solved"] == 0  # la referencia nunca cuenta como resolución


def test_make_participant_specs():
    assert make_participant("solver:kociemba").name == "solver:kociemba"
    assert make_participant("reference").kind == "reference"
    assert make_participant("agent:random:5").budget == 5
    assert isinstance(make_participant("tcp:0"), TcpAgent)
    assert isinstance(make_participant("subprocess:echo hi"), SubprocessAgent)
    for bad in ("solver:nope", "agent:x", "subprocess:", "zzz"):
        with pytest.raises(ValueError):
            make_participant(bad)


def test_state_after_trial_and_events_for_viewer(lab):
    _prepared(lab, 3)
    seq0 = lab.env.last_event_seq
    lab.run_trial(SolverParticipant("reference"), timeout_s=60)
    evs = lab.env.events_since(seq0)
    assert len(evs) == lab.store.load()[-1]["moves"]
    assert lab.trial.control.state == RunState.FINISHED
