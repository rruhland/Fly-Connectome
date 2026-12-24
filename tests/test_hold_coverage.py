"""Independent checks on CL784's matched, quantized increments."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from scripts.continual import real_envelope as envelope

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "artifacts/cl784_hold_coverage/results.json"
MODULE = "./scripts/continual/hold_coverage.cjs"


def node(code):
    if not shutil.which("node"):
        pytest.skip("Node needed for the actuator model")
    return subprocess.check_output(
        ["node", "-e", f'const study = require("{MODULE}");\n' + code], cwd=ROOT
    )


def test_hold_alignment_reversals_and_timing_allowance():
    node("""
    const assert=require("node:assert/strict");
    const x=v=>[v,0,0];
    // The read selecting the changed target ends the old hold. Neither an
    // adjacent-step match nor a reversal may carry across a changed write.
    const samples=[[1,0,0],[1,2,0],[1,0,0],[2,2,-2],[2,2,0],[2,0,0]].map(
      ([target,q,model],i)=>({id:1,t:i*33,u:x(target),q:[x(q),x(model)]}));
    const rows=study.events(study.intervals(samples)).filter(r=>r.axis==="shoulder");
    assert.deepEqual(rows.map(r=>r.held),[false,true,true,false,true]);
    const score=rows.map(r=>study.compare(r,1));
    assert.ok(score[1].miss && !score[1].stillQuiet && !score[1].stillWrong);
    assert.ok(score[2].wrong && !score[2].miss && score[2].turnMiss);
    assert.ok(score[1].hidden && score[2].hidden);
    assert.ok(score[4].stillQuiet && !score[4].turn && !score[4].hidden);
    samples.at(-1).id=2;
    assert.throws(()=>study.intervals(samples),/Trace boundary/);
    """)


def test_quantized_trajectories_match_two_prior_studies():
    simulated = json.loads(node("""
    const {parse}=require("./scripts/continual/desk_response.cjs");
    const {source,gainFile}=require("./artifacts/cl784_hold_coverage/results.json");
    const {gain}=require("./"+gainFile);
    const {execFileSync}=require("node:child_process");
    const tape=parse(execFileSync("git",["show",source],{encoding:"utf8"}));
    console.log(JSON.stringify(tape.slice(10).map(t=>
      [study.replay(t,gain,false),study.replay(t,gain,true)])));
    """))
    gain = np.array(json.loads(envelope.GAIN.read_text())["gain"])
    holds = json.loads((ROOT / "artifacts/cl753_repeat_settling/holds.json").read_text())
    efforts, _ = envelope.public_rows()
    for (number, (trace, _)), models, history in zip(efforts.items(), simulated, holds, strict=True):
        assert history["id"] == number
        target = envelope.counts(trace.target) * envelope.STEP
        for swap, model in enumerate(models):
            forecast = envelope.response(target, gain, swap)
            np.testing.assert_array_equal(np.array(model)[:, 0], envelope.counts(forecast))
        for i, key in enumerate(("nominal", "single", "opposite", "repeat", "inverse")):
            old = np.array([r[key] for r in history["rows"]])
            np.testing.assert_array_equal(np.array(models[0])[:, i, 0], envelope.counts(old))


def test_hold_counts_and_observed_misses():
    results = json.loads(STUDY.read_text())
    if shutil.which("node"):
        assert subprocess.check_output(["node", MODULE], cwd=ROOT) == STUDY.read_bytes()
    attempts, _ = envelope.public_rows()
    primary = results["primary"]
    assert set(primary["ids"]) == attempts.keys() - {56}
    assert results["waveSource"]["ids"] == [56]
    readings = []
    for number in primary["ids"]:
        trace, _ = attempts[number]
        held = np.all(np.diff(envelope.counts(trace.target), axis=0) == 0, axis=1)[:-1]
        readings.extend(np.diff(envelope.counts(trace.encoder), axis=0)[1:][held])
    total = primary["held"]["both"]
    assert np.size(readings) == total["n"] == 180
    assert (np.abs(readings) >= 2).sum() == total["seen"] == 28
    assert total["missIds"] == [58] and total["stillQuiet"] == 1
    assert total["turns"] == total["turnMiss"] == 1
    assert total["beyondMax"] == 5 and total["falseAlarm"] == 58
    miss, = [e for e in primary["details"] if e["all"]["miss"]]
    assert miss["axis"] == "wrist" and not miss["wrote"]
    assert miss["previous"] == [0] + [-1]*10
    assert miss["observed"] == -2 and miss["models"] == [-1]*10
    turn, = [e for e in primary["details"] if e["all"]["turn"]]
    assert turn["id"] == 51 and turn["axis"] == "shoulder"
    assert turn["previous"][0] == -4 and turn["observed"] == 2
    assert all(a > -2 or b < 2 for a, b in zip(turn["previous"][1:], turn["models"], strict=True))
