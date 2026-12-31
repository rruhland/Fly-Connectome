"""CL1972. Pure-Python zipapp, receipt discipline and privacy tests."""
import ast
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import field_receipts as fr
from scripts.continual import ready_kit_cli as app
from scripts.continual import ready_kit_replay as shadow
from scripts.continual.ready_kit_motor import Playback, TICK, counts

ROOT = Path("artifacts/cl1972_ready_kit")
APP = ROOT/"ready-kit.pyz"


@pytest.fixture(scope="module")
def bundle():
    with ZipFile(APP) as z:
        yield app.Bundle(z)


@pytest.fixture
def offer(bundle):
    return json.loads(bundle.read("offers/01-2.json"))


@pytest.fixture
def local(bundle):
    return json.loads(bundle.read("examples/1.json"))


def isolated(tmp_path, *args, ok=True):
    program = tmp_path/APP.name
    if not program.exists():
        program.write_bytes(APP.read_bytes())
    result = subprocess.run([sys.executable, "-I", "-S", "-B", program.name, *args],
                            cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == (0 if ok else 2), result.stderr
    return result


def test_zip_imports(bundle):
    allowed = {"argparse", "collections", "dataclasses", "hashlib", "json", "math",
               "pathlib", "statistics", "struct", "sys", "zipfile", "kit"}
    assert set(bundle.files) == set(bundle.archive.namelist())-{"manifest.json"}
    for name in bundle.files:
        data = bundle.read(name)
        if name.endswith(".py"):
            for node in ast.walk(ast.parse(data)):
                if isinstance(node, ast.Import):
                    assert all(a.name in allowed for a in node.names)
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    assert node.module.split(".")[0] in allowed
    assert APP.stat().st_size < 1_000_000


def test_restart_in_empty_directory(tmp_path):
    full = json.loads(isolated(tmp_path, "demo", "--json").stdout)
    assert full == json.loads((ROOT/"demo.json").read_bytes())
    assert len(list(tmp_path.iterdir())) == 1
    prefix = json.loads(isolated(tmp_path, "demo", "--through", "4", "--save", "state.json",
                                 "--json").stdout)
    state = tmp_path/"state.json"
    before = state.read_bytes()
    assert json.loads(before) == prefix["checkpoint"]
    suffix = json.loads(isolated(tmp_path, "demo", "--resume", "state.json", "--json").stdout)
    assert full["offers"] == prefix["offers"] + suffix["offers"]
    assert full["checkpoint"] == suffix["checkpoint"]
    assert full["restart_identical"] is True
    assert full["checkpoint"]["memory"]["count"] == 10
    assert [full["totals"][k]["returns"] for k in ("online", "broad", "quick")] == [30, 14, 33]
    assert [o["offer"] for o in full["offers"] if not o["updated"]] == [2, 6]
    assert full["offers"][2]["first_changed_read"] == 7
    isolated(tmp_path, "demo", "--through", "1", "--save", "state.json", ok=False)
    assert state.read_bytes() == before


def test_review_no_writes_or_private_output(tmp_path, local):
    builtins = json.loads(isolated(tmp_path, "review", "--json").stdout)
    assert all(r["checkpoint_comparison"] is None for r in builtins["records"])
    local["initial_memory"] = {"private": "secret-checkpoint"}
    local["summary"]["motion"] = {"private": "secret-summary"}
    file = tmp_path/"private-name.json"
    file.write_bytes(app.canonical(local))
    before = file.read_bytes()
    run = isolated(tmp_path, "review", file.name, "--json")
    assert json.loads(run.stdout)["records"] == builtins["records"][:1]
    assert file.read_bytes() == before
    for corrupt in (b'{"version": 3, "version": 2}', b'not-json', b'{"secret": true}'):
        file.write_bytes(corrupt)
        failure = isolated(tmp_path, "review", file.name, "--json", ok=False)
        assert "error" in json.loads(failure.stdout)["records"][0]
        assert all(token not in failure.stdout+failure.stderr for token in ("private", "secret"))
    assert len(list(tmp_path.iterdir())) == 2


def test_compare_checkpoint_without_credit(tmp_path):
    file = tmp_path/"example-state.json"
    before = (ROOT/"after-04.json").read_bytes()
    file.write_bytes(before)
    run = isolated(tmp_path, "review", "--compare", file.name, "--json")
    assert file.read_bytes() == before
    result = json.loads(run.stdout)
    assert result == json.loads((ROOT/"review.json").read_bytes())
    for row in result["records"]:
        c = row["checkpoint_comparison"]
        assert c["motor"] == "quick"
        assert 0 < c["changed_vs_broad"] <= c["shared_reads"] == row["proposal_reads"]
        assert row["motor_updates"] == 0
    file.write_text('{"schema":"other"}')
    isolated(tmp_path, "review", "--compare", file.name, ok=False)


@pytest.mark.parametrize("field", ["missing", "checksum", "order", "mode", "negative",
                                   "later", "not_finite", "boolean", "wrong_shape", "extra"])
def test_checkpoint_admission(bundle, field):
    data = json.loads((ROOT/"after-04.json").read_bytes())
    assert app.restore(bundle, data)[1].count == 3
    if field == "missing":
        del data["memory"]
    elif field == "checksum":
        data["checksum"] = None
    elif field == "order":
        data["memory"]["belief"].reverse()
    elif field == "mode":
        data["schema"] = "different"
    elif field == "negative":
        data["memory"]["count"] = -1
    elif field == "later":
        data["through"] = 13
    elif field == "not_finite":
        data["memory"]["belief"][0] = float("nan")
    elif field == "boolean":
        data["memory"]["count"] = True
    elif field == "wrong_shape":
        data["memory"]["belief"] = [1., 2.]
    elif field == "extra":
        data["private"] = "unexpected"
    with pytest.raises(ValueError):
        app.restore(bundle, data)


def test_only_selected_tapes_and_scores_last(monkeypatch, bundle):
    accessed = []
    original = bundle.read

    def watch(key):
        accessed.append(key)
        return original(key)

    monkeypatch.setattr(bundle, "read", watch)
    result = app.demo(bundle, through=3)
    assert accessed[:3] == ["offers/01-2.json", "offers/02-0.json", "offers/03-0.json"]
    assert accessed[-1] == "grades.json" and "grades.json" not in accessed[:-1]
    assert result["checkpoint"]["memory"]["count"] == 2


def test_association_and_missing_receipt(bundle, offer):
    broad = shadow.replay(offer, bundle.weights[2])
    assert not broad.mismatch
    assert len(shadow.demonstration(broad)) == 22
    other = shadow.replay(offer, bundle.weights[0])
    assert other.mismatch
    with pytest.raises(ValueError):
        shadow.demonstration(other)
    with pytest.raises(ValueError):
        shadow.demonstration(replace(broad, proposals=broad.proposals[:-1]))
    del offer["exchanges"][-1]["ack"]
    with pytest.raises(fr.InvalidRecord):
        shadow.replay(offer, bundle.weights[2])


def test_actual_receipt_overrides_proposal(bundle, offer):
    player = Playback(bundle.weights[2])
    steps = fr.parse(offer).steps
    for s in steps:
        p, _ = player.predict(s.observation)
        if p.enabled:
            assert any(p.change)
            with pytest.raises(ValueError):
                player.predict(s.observation)
            # Simulated owner holds an unchanged verified reference instead.
            player.accept(replace(s.receipt, issued=s.observation.ref, wrote=False, retained=True))
            assert player.rate == (0, 0, 0)
            assert player.expected == s.observation.ref
            with pytest.raises(ValueError):
                player.accept(s.receipt)
            return
        player.accept(s.receipt)
    pytest.fail("Expected a nonzero proposal")


def test_late_final_receipt_and_interruption_never_commit(bundle, offer):
    row = offer["exchanges"][-1]
    row.update(ack=row["sampled"]+.055, late=True)
    result = shadow.replay(offer, bundle.weights[2])
    assert "late acknowledgment" in result.attempt.reasons
    with pytest.raises(ValueError):
        shadow.demonstration(result)
    row["late"] = False
    with pytest.raises(fr.InvalidRecord):
        shadow.replay(offer, bundle.weights[2])
    bad = json.loads(bundle.read("examples/3.json"))
    review = shadow.review(bad, bundle.weights[2])
    assert review["record_issues"] and review["motor_updates"] == 0


@pytest.mark.parametrize("fault", ["role", "version", "clock", "ack", "receipt", "short",
                                   "joint", "image", "wrist", "axis", "gripper", "duplicate"])
def test_strict_validation(bundle, local, fault):
    r = local["exchanges"][20]
    if fault == "role":
        local["summary"]["role"] = "other"
    elif fault == "version":
        local["version"] = 2
    elif fault == "clock":
        r["sampled"] = r["start"]-.01
    elif fault == "ack":
        r["ack"] = r["before_write"]-.01
    elif fault == "receipt":
        r["issued"][2] += .1
    elif fault == "short":
        del local["exchanges"][-1]
    elif fault == "joint":
        del r["q"][-1]
    elif fault == "image":
        local["table_processing"][0][1] = local["samples"][0]["sampled"]+.001
    elif fault == "wrist":
        i = next(i for i, t in enumerate(local["onset"]["wrist"]) if t)
        local["onset"]["wrist"][i][1] = local["samples"][i]["sampled"]+.001
    elif fault == "axis":
        local["drive"] = dict(joints=list(reversed(fr.JOINTS)))
    elif fault == "gripper":
        r["issued"][5] += .005
    elif fault == "duplicate":
        local["samples"][1]["stamp"] = local["samples"][0]["stamp"]
    with pytest.raises(fr.InvalidRecord):
        shadow.review(local, bundle.weights[2])


def test_visible_observations_only(monkeypatch, bundle, local):
    seen = []
    original = Playback.predict

    def spy(self, obs):
        assert obs.home is obs.limits is obs.since_activation is None
        assert all(f.point is None for f in obs.frames)
        assert obs.start is not None
        seen.append(obs.time)
        return original(self, obs)

    monkeypatch.setattr(Playback, "predict", spy)
    current = shadow.replay(local, bundle.weights[2])
    assert len(seen) == len(local["exchanges"]) == len(current.proposals)
    assert current.attempt.steps[-1].receipt is None
    changed = deepcopy(local)
    changed["summary"].update(end="Other", updates=123456)
    changed["initial_memory"] = {"hidden": 123}
    changed["samples"][-1]["point"] = None
    assert current.proposals == shadow.replay(changed, bundle.weights[2]).proposals
    # The current observation is consumed before a malformed suffix can fail.
    seen.clear()
    del local["exchanges"][4]["request"]
    with pytest.raises(fr.InvalidRecord):
        shadow.replay(local, bundle.weights[2])
    assert len(seen) == 5


def test_unavailable_marks_are_not_evidence(bundle, local):
    for marks in local["marks"]:
        marks[2] = None
    local["onset"]["wrist"] = [None]*len(local["marks"])
    result = shadow.review(local, bundle.weights[2])
    assert result["missing_wrist"] == result["decision_frames"]
    assert not result["cue_seen"] and result["proposal_reads"] == 0
    assert result["motor_updates"] == 0


def test_stale_and_retained_reads(bundle, local):
    result = shadow.review(local, bundle.weights[2])
    assert result["stop"] == "expired"
    assert result["terminal_frames"] == 1 and result["stale_reads"] == 36
    assert result["moved_after_retained"] == 9
    assert result["retained_endpoints"] == 37
    assert result["active_exchange_ms"] == [19., 19., 19.]
    assert result["active_ack_after_read_ms"] == [8., 8., 8.]
    assert 0 < result["opening_pitch_counts"] <= 8
    assert result["first_pitch_motion_ms"] == 33.33


def test_out_of_practice_rate_and_hold(bundle, offer):
    steps = fr.parse(offer).steps
    for hold in (False, True):
        player = Playback(bundle.weights[2])
        for i, step in enumerate(steps):
            p, _ = player.predict(step.observation)
            if p.enabled:
                step_ref = list(step.observation.ref)
                step_ref[1] += 10*TICK
                issued = tuple(step_ref)
                player.accept(replace(step.receipt, issued=issued, hold=hold))
                assert hold or counts(issued, step.observation.ref)[1] == 10
                next_p, _ = player.predict(replace(steps[i+1].observation, ref=issued))
                assert not any(next_p.change) and next_p.ended
                assert player.stop == ("invalid or interrupted receipt" if hold else
                                       "outside simulated practice")
                break
            player.accept(step.receipt)
        else:
            pytest.fail("Expected activation")
