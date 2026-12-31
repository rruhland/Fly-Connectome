"""CL2018 portable Ready v3 comparisons on public synthetic data only."""
from copy import deepcopy
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile

import pytest

from scripts.continual import field_receipts as reader, ready_edge as motor
from scripts.continual import ready_edge_cli as cli, ready_edge_replay as replay
from scripts.continual.ready_edge_memory import Curve, guarded

ROOT = Path("artifacts/cl2018_ready_edge")
PROGRAM = (ROOT/"ready-edge.pyz").resolve()
SOURCE = Path("artifacts/cl1952_field_receipts/example")
NAMES = ("001.json", "002.json", "003.json")


@pytest.fixture
def settings():
    with ZipFile(PROGRAM) as archive:
        return cli.checked(archive)


@pytest.fixture
def record():
    return reader.load(SOURCE/NAMES[0])


def invoke(home, *args, valid=True):
    before = {p.name: p.read_bytes() for p in home.iterdir() if p.is_file()}
    result = subprocess.run([sys.executable, "-I", "-S", "-B", PROGRAM, *args], cwd=home,
                            capture_output=True, text=True, timeout=15)
    assert {p.name: p.read_bytes() for p in home.iterdir() if p.is_file()} == before
    if valid:
        assert result.returncode == 0, result.stderr
        return result.stdout
    assert result.returncode == 2 and not result.stdout and "Traceback" not in result.stderr
    return result.stderr


def copies(home):
    for name in NAMES:
        (home/name).write_bytes((SOURCE/name).read_bytes())


def test_isolated_demo_replays_only_matching_simulated_tapes(tmp_path):
    data = json.loads(invoke(tmp_path, "demo", "--json"))
    assert data == json.loads((ROOT/"demo.json").read_bytes())
    assert len(data["histories"]) == 4
    for h in data["histories"]:
        assert len(h["offers"]) == 6
        assert h["offers"][0]["prior_updates"] == h["offers"][0]["changed_from_frozen"] == 0
        assert not any(o["changed_from_issue"] for o in h["offers"])
        assert ("tilt_sensitivity" in h["offers"][0]) == (h["mode"] == "side")
        assert all(set(o["simulation"]) == {"power", "strict"} for o in h["offers"])
    assert not list(tmp_path.iterdir())


def test_isolated_comparison_and_restart(tmp_path):
    copies(tmp_path)
    raw = invoke(tmp_path, "review", *NAMES, "--json")
    result = json.loads(raw)
    assert result == json.loads((ROOT/"review.json").read_bytes())
    assert result["updates"] == 2
    rows = result["offers"]
    assert [x["shared_reads"] for x in rows] == [22, 15, 17]
    assert [x["changed_from_frozen"] for x in rows] == [0, 8, 10]
    assert not rows[-1]["learned"] and rows[1]["estimate_after"] == rows[-1]["estimate_after"]
    assert rows[1]["first_difference"] == dict(
        read=22, elapsed_ms=700., carry=[3, 8, 8], frozen=[8, 8, 8], observed_issue=[7, 8, 8],
        measured_next=[1, 2, 1], logged_active=True, retained=False)
    assert not any(v in raw for v in (NAMES[0], "2592099", "home", "simulation", "power"))
    prefix = json.loads(invoke(tmp_path, "review", *NAMES[:2], "--json"))
    assert prefix["offers"] == rows[:2]
    reset = json.loads(invoke(tmp_path, "review", NAMES[1], "--json"))
    assert reset["offers"][0]["changed_from_frozen"] == 0
    assert invoke(tmp_path, "review", *NAMES, "--json") == raw
    assert "drop 2, read 22" in invoke(tmp_path, "review", *NAMES)


def test_order_rejection_and_private_errors(tmp_path):
    copies(tmp_path)
    for args in (("demo", NAMES[0]), ("review",), ("review", NAMES[1], NAMES[0]),
                 ("review", NAMES[0], NAMES[0])):
        invoke(tmp_path, *args, valid=False)
    private = tmp_path/"private-user-name.json"
    private.write_text('{"version":3,"version":3}')
    assert private.name not in invoke(tmp_path, "review", private.name, valid=False)
    test = json.loads((tmp_path/NAMES[1]).read_text())
    test.pop("synthetic")
    private.write_text(json.dumps(test))
    invoke(tmp_path, "review", NAMES[0], private.name, valid=False)
    assert "Local Ready copies" in invoke(tmp_path, "review", private.name)
    test["exchanges"][0]["start"] = json.loads((tmp_path/NAMES[0]).read_text())["terminal_feedback"]["sampled"]
    test["synthetic"] = True
    private.write_text(json.dumps(test))
    invoke(tmp_path, "review", NAMES[0], private.name, valid=False)


def test_only_plain_copies_are_opened(tmp_path, monkeypatch):
    copies(tmp_path)
    external = (tmp_path/NAMES[0]).resolve()
    monkeypatch.chdir(tmp_path)
    (tmp_path/"link.json").symlink_to(external)
    (tmp_path/"folder.json").mkdir()
    for name in ("link.json", "folder.json", "a.npz", "example.pkl", "AUX.json", "COM1.json",
                 "/dev/null", "../001.json", "a/b.json", "a:b.json", r"a\b.json", str(external)):
        with pytest.raises(ValueError):
            cli._local(name)


def test_corrupt_self_archive_refused_no_extraction(tmp_path):
    blob = BytesIO(PROGRAM.read_bytes())
    with ZipFile(blob, "a") as archive:
        archive.writestr("../untouched", "irrelevant")
    with ZipFile(blob) as archive, pytest.raises(ValueError):
        cli.checked(archive)
    assert not list(tmp_path.iterdir())


def test_independent_original_memory_and_action_sequence(settings):
    from scripts.continual import edge_return_live as original
    actor = original.prior.player("curve")
    memory = Curve()
    for name in NAMES:
        row = replay.replay(reader.load(SOURCE/name), settings, memory)
        params, _ = original.coefficients("sense")
        player = original.active.Session(actor.weights(), params, actor.estimate().values())
        player.vision = original.replay.Optics("paired")
        trace = original.guard.Trace()
        for step, p in zip([s for s in row.attempt.steps if s.receipt], row.proposals["carry"], strict=True):
            o = replace(step.observation, since_activation=None, home=None, limits=None,
                        frames=tuple(replace(f, point=None) for f in step.observation.frames))
            prediction = player.predict(o)
            assert prediction == p
            player.accept(step.receipt)
            trace.observe(o, prediction, step.receipt)
        if row.attempt.eligible:
            actor.update(trace.reading())
        memory = row.next_memory
        assert actor.count == memory.count
        assert memory.estimate() == pytest.approx(actor.estimate().values(), abs=1.e-10)
        assert memory.weights(settings) == pytest.approx(actor.weights(), abs=1.e-10)


def test_no_future_selection_or_checkpoint_fields(settings, record, monkeypatch):
    good = replay.replay(record, settings, Curve())
    original = replay.Player.predict
    visited = []

    def predict(self, obs):
        assert obs.since_activation is obs.limits is obs.home is obs.start is None
        assert all(f.point is None for f in obs.frames)
        p = original(self, obs)
        visited.append(p)
        return p

    monkeypatch.setattr(replay.Player, "predict", predict)
    record.update(initial_memory={"old": "unused"}, reward=100)
    record["summary"]["end"] = "Operator interrupt"
    interrupted = replay.replay(record, settings, Curve())
    assert good.proposals == interrupted.proposals
    assert interrupted.next_memory == Curve()
    record["exchanges"][25]["ack"] = -1.
    visited.clear()
    with pytest.raises(reader.InvalidRecord):
        replay.replay(record, settings, Curve(), controls=False)
    assert visited == good.proposals["carry"][:26]


def test_actual_receipt_takes_precedence_over_rounded_request(settings, record):
    before = replay.replay(record, settings, Curve())
    record["exchanges"][38]["request"][1] = .001  # roundable to retained target
    rounded = replay.replay(record, settings, Curve())
    assert before.next_memory == rounded.next_memory and before.proposals == rounded.proposals
    # Change one actual issue, then restore the original target one read later.
    here, following = record["exchanges"][21:23]
    for item in (here["issued"], following["ref"]):
        item[1] -= motor.TICK
    here["request"][1] -= motor.TICK/reader.STRIDE
    following["request"][1] += motor.TICK/reader.STRIDE
    after = replay.replay(record, settings, Curve())
    assert after.proposals["carry"][:22] == before.proposals["carry"][:22]
    assert after.trace.ref != before.trace.ref and after.trace.q == before.trace.q
    assert after.next_memory.body != before.next_memory.body
    assert after.next_memory.matrix == before.next_memory.matrix


def test_no_update_after_optical_hold_or_bad_ack_even_after_expiry(settings, record):
    prior = replay.replay(record, settings, Curve()).next_memory
    rows = record["exchanges"]
    record["wrist_relay"].update(holds=[rows[55]["sampled"]], resumed=[rows[56]["sampled"]])
    late = replay.replay(record, settings, prior)
    assert late.player.stop == "expired" and "optical hold" in late.reasons
    assert late.next_memory is prior
    record["wrist_relay"].update(holds=[], resumed=[])
    record["terminal_feedback"] = None
    rows[-1]["late"] = True
    fault = replay.replay(record, settings, prior)
    assert "late acknowledgment" in fault.reasons and fault.next_memory is prior


def test_sparse_and_inconsistent_repeated_wrist(settings, record):
    assert replay.report(replay.replay(record, settings, Curve()))["repeated_wrist"] == 4
    broken = deepcopy(record)
    broken["onset"]["wrist"][4][1] -= .0001
    with pytest.raises(reader.InvalidRecord):
        replay.replay(broken, settings, Curve())
    for m in record["marks"]:
        m[2] = None
    record["onset"]["wrist"] = [None]*len(record["marks"])
    sparse = replay.replay(record, settings, Curve())
    assert "no paired engagement" in sparse.reasons and sparse.next_memory.count == 0


def test_no_update_when_optical_arc_unsupported(settings, record):
    points = [(i/30., .03, .008) for i in range(28)]
    assert not guarded(points)
    for idx, event in enumerate(record["samples"]):
        if event["sampled"] > record["active"]+.05:
            record["marks"][idx][1] = None
            event["point"] = None
    absent = replay.replay(record, settings, Curve())
    assert absent.trace.enabled and "no supported arc" in absent.reasons
    assert not absent.next_memory.count


def test_receipt_order_invalid_step_and_bounds(settings, record):
    session = motor.Player(settings, Curve())
    first = reader.parse(record).steps[0]
    with pytest.raises(ValueError):
        session.accept(first.receipt)
    session.predict(first.observation)
    with pytest.raises(ValueError):
        session.predict(first.observation)
    session.accept(replace(first.receipt, valid=False))
    assert session.stop
    # Out-of-domain reference even when the preceding receipt agrees.
    session = motor.Player(settings, Curve())
    session.predict(first.observation)
    ref = list(first.observation.ref)
    ref[1] += 35*motor.TICK
    session.accept(replace(first.receipt, issued=tuple(ref)))
    session.active = True
    session.screen.cue = replace(next(p.cue for p in replay.replay(record, settings, Curve()).proposals["carry"]
                                      if p.enabled), stamp=.02)
    p = session.predict(replace(first.observation, ref=tuple(ref), time=.033, frames=()))
    assert p.ended and not p.enabled and p.reason == "outside simulated practice"
    assert not any(p.change)


def test_waiting_reads_never_count_as_active_body_receipts(settings):
    raw = reader.load(SOURCE/NAMES[2])
    row = replay.replay(raw, settings, Curve())
    result = replay.report(row)
    assert result["shared_idle_reads"] == 2
    assert len(row.trace.ref) == 13  # Two early enables precede the logger's first issue.
    assert result["confirmed_reads"] == 15
    assert not row.next_memory.count


def test_no_logged_activation_no_learning(settings, record):
    record["active"] = record["terminal_feedback"] = None
    record["summary"]["detected_release"] = False
    record["samples"] = record["samples"][:-1]
    record["marks"] = record["marks"][:-1]
    record["table_processing"] = record["table_processing"][:-1]
    record["onset"]["wrist"] = record["onset"]["wrist"][:-1]
    record["summary"]["captures"] -= 1
    for step in record["exchanges"]:
        step.pop("output_caps_raw", None)
        step.update(wrote=False, retained=False, request=[0.]*5,
                    issued=record["exchanges"][0]["ref"], ref=record["exchanges"][0]["ref"])
    row = replay.replay(record, settings, Curve())
    assert row.trace.enabled and not row.trace.ref
    assert "inactive" in row.reasons and not row.next_memory.count


def test_overlong_idle_start_blocks_memory_without_changing_prediction(settings, record):
    reference = replay.replay(record, settings, Curve())
    record["exchanges"][0]["start"] -= .060
    row = replay.replay(record, settings, Curve())
    assert row.proposals == reference.proposals
    assert "incomplete exchange" in row.reasons and not row.next_memory.count


def test_simulation_grade_requires_complete_action_agreement(settings):
    with ZipFile(PROGRAM) as archive:
        tape = json.loads(archive.read("demo.json"))[0][0]
    row = replay.replay(tape["record"], settings, Curve(), idle_tilt=tape["tilt"])
    replay.verify_match(row)
    predictions = row.proposals["carry"]
    j = next(i for i, p in enumerate(predictions) if p.enabled and any(p.change))
    predictions[j] = replace(predictions[j], change=(0.,)*5)
    with pytest.raises(ValueError, match="Unmatched"):
        replay.verify_match(row)
