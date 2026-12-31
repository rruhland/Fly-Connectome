"""CL2114 synthetic records only. No device, setup or simulator."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.continual import rehearsal114 as core, rehearsal114_cli as cli, rehearsal114_build as build
from scripts.continual import rehearsal114_score as score

PROGRAM = (build.ROOT/build.APP).resolve()
EXAMPLES = [p.resolve() for p in build.EXAMPLES]


@pytest.fixture
def data():
    return cli.contents(PROGRAM)


def test_exact_native_prefix_and_learning(data):
    model, tapes = data
    records = tapes["histories"]["acquired"]
    native = build.load(build.SOURCE/"mjpg-0.json.gz")["carry"][:2]
    assert records[:2] == [build.convert(r) for r in native]
    counts = score.witness(cli, model, native, "carry")
    assert counts["reads"] == 120 and counts["curve_updates"] == 2 and counts["face_updates"] == 66


def test_per_read_numerics_and_reset(data):
    model, tapes = data
    a, b = cli.history(tapes["histories"]["acquired"][:2], model, detail=True)["offers"]
    assert a["changed_vs"]["reset"] == 0 and a["changed_vs"]["fixed"] == 5
    assert b["changed_vs"]["reset"] > 0
    assert a["after"] == b["before"]
    assert a["curve_reads"] == 1 and a["face_reads"] == 33
    assert all(len(d["issued"]) == 5 and d["issued"] == d["proposed"]["carry"]
               for d in a["decisions"] if d["logged_active"])
    assert a["decisions"][-1]["next_encoder_delta"] is not None  # terminal feedback only


def test_earlier_policy_is_distinguished(data):
    model, tapes = data
    s = cli.history(tapes["histories"]["earlier"][:1], model)["offers"][0]
    assert s["changes_before_proposal"] > 0 and s["different_issue"] > 0
    assert s["delay_ms"] > 180 and s["minimum_remaining_ms"] > 0


def test_supported_reversal_is_a_false_cue(data):
    model, tapes = data
    negative = tapes["negative"]
    assert cli.supported(negative[:-1], model) is None
    assert cli.supported(negative, model)["elapsed_ms"] == 300.


def test_no_prediction_on_missing_or_duplicate_receipt(data):
    model, tapes = data
    record = tapes["histories"]["acquired"][0]
    step = next(core.reader.iter_steps(record))
    actor = core.Actor(model, core.Memory())
    obs = core.public(step.observation)
    assert obs.since_activation is None and obs.start is None and obs.home is None and obs.limits is None
    assert all(f.point is None for f in obs.frames)
    actor.predict(obs)
    with pytest.raises(ValueError):
        actor.predict(obs)
    actor.accept(step.receipt)
    with pytest.raises(ValueError):
        actor.accept(step.receipt)


@pytest.mark.parametrize("field", ["ack", "issued", "camera", "wrist", "suffix", "idle"])
def test_damage_never_becomes_memory(data, field):
    model, tapes = data
    first, d = tapes["histories"]["acquired"][:2]
    prior = core.replay(first, model).after
    before = repr(prior)
    write = next(e for e in d["exchanges"] if e["wrote"])
    if field == "ack":
        write["ack"] = write["sampled"]-.01
    elif field == "issued":
        write["issued"][1] += 2*core.TICK
    elif field == "camera":
        d["table_processing"][0][1] = d["samples"][0]["sampled"]+.001
    elif field == "wrist":
        d["onset"]["wrist"][0][1] = d["samples"][0]["sampled"]+.001
    elif field == "suffix":
        d["summary"]["cycles"] -= 1
    else:
        write["idle_gap"] = True
    with pytest.raises(core.reader.InvalidRecord):
        core.replay(d, model, prior)
    assert repr(prior) == before


def test_interruption_no_commit_or_future_leak(data):
    model, tapes = data
    d = tapes["histories"]["acquired"][0]
    clean = core.replay(d, model)
    d["summary"]["end"] = "Timing discontinuity"
    d["initial_memory"] = {"arbitrary": [99]}
    d["scene"] = "unsupported"
    d["outcome"] = "a later label"
    bad = core.replay(d, model)
    assert clean.proposals == bad.proposals
    assert clean.after != bad.after == bad.before
    assert bad.actor.drive.errors == clean.actor.drive.errors and bad.reasons


def test_two_first_proposals_ignore_later_actions(data):
    model, tapes = data
    d = tapes["histories"]["acquired"][0]
    log = d["exchanges"]
    changed = next(i for i, e in enumerate(log) if e["wrote"])
    original = core.replay(d, model)
    # A valid changed acknowledgment on the last read cannot affect its own proposal.
    last = log[-1]
    assert changed < len(log)-1
    last["request"] = [0.]*5
    last["issued"] = last["ref"].copy()
    d["terminal_feedback"]["ref"] = last["issued"][:5]
    other = core.replay(d, model)
    assert original.proposals == other.proposals
    assert original.attempt.steps[-2].receipt.issued != other.attempt.steps[-2].receipt.issued


def test_earlier_issued_position_is_authoritative(data):
    model, tapes = data
    d = tapes["histories"]["earlier"][0]
    row = core.replay(d, model)
    i = next(i for i, p in enumerate(row.proposals) if p.enabled)
    actor = core.Actor(model, core.Memory())
    for s in row.attempt.steps[:i+1]:
        actor.predict(core.public(s.observation))
        actor.accept(s.receipt)
    assert actor.rate == core.counts(s.receipt.issued, s.observation.ref)[1:4]
    assert actor.expected == s.receipt.issued


def run(tmp, *args):
    return subprocess.run([sys.executable, "-I", "-S", "-B", build.APP, *args],
                          cwd=tmp, capture_output=True, text=True)


def test_standalone_copies_local_only(tmp_path):
    (tmp_path/build.APP).write_bytes(PROGRAM.read_bytes())
    for src in EXAMPLES[:2]:
        (tmp_path/src.name).write_bytes(src.read_bytes())
    ok = run(tmp_path, "review", "001.json", "002.json", "--json")
    assert ok.returncode == 0
    out = json.loads(ok.stdout)
    assert len(out["histories"]["local"]["offers"]) == 2
    assert "2592099" not in ok.stdout and "001.json" not in ok.stdout
    assert {p.name for p in tmp_path.iterdir()} == {build.APP, "001.json", "002.json"}
    (tmp_path/"private-copy.json").symlink_to(tmp_path/"001.json")
    for names in (["private-copy.json"], ["../private-copy.json"], ["002.json", "001.json"]):
        bad = run(tmp_path, "review", *names)
        assert bad.returncode and not bad.stdout and "private-copy" not in bad.stderr


def test_reject_mixed_or_changed_reference(data, tmp_path, monkeypatch):
    model, _ = data
    monkeypatch.chdir(tmp_path)
    Path("a.json").write_bytes(EXAMPLES[0].read_bytes())
    second = json.loads(EXAMPLES[1].read_bytes())
    for mutate in ("synthetic", "ref"):
        if mutate == "synthetic":
            second["synthetic"] = False
        else:
            second["synthetic"] = True
            for step in second["exchanges"]:
                step["ref"][5] = step["issued"][5] = .45
        Path("b.json").write_text(json.dumps(second))
        with pytest.raises(ValueError, match="Record 2"):
            cli.history(["a.json", "b.json"], model, local=True)
