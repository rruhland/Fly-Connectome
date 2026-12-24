"""Cross-check CL809's retrospective counts against the public CSV and CL738."""
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from scripts.continual import real_envelope as envelope


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "artifacts/cl809_held_timing/results.json"
MODULE = "./scripts/continual/held_timing.cjs"


@pytest.mark.skipif(not shutil.which("node"), reason="Node required for CL784 replay")
def test_exact_replay_and_categories():
    assert subprocess.check_output(["node", MODULE], cwd=ROOT) == REPORT.read_bytes()
    subprocess.run(["node", "-e", f'const study = require("{MODULE}");' + """
      const check = require("node:assert/strict");
      const {classify, windows} = study;
      check.equal(classify([0,-2], [-1,-1]), "later");
      check.equal(classify([-5,0], [-3,-2]), "earlier");
      check.equal(classify([1,1], [0,2]), "small");
      check.equal(classify([2,0], [2,0]), "same");
      check.equal(classify([-1,3], [1,1]), "other");
      check.equal(classify([-2,0], [1,1]), "differentNet");
      check.throws(() => windows([{id:51,end:33}, {id:52,t:33}]), /Nonconsecutive/);
    """], check=True, cwd=ROOT)


def test_all_nominal_windows_and_terminal_paths():
    data = json.loads(REPORT.read_text())
    traces, _ = envelope.public_rows()
    gain = np.array(json.loads(envelope.GAIN.read_text())["gain"])
    cases = []
    assert [row["id"] for row in data["attempts"]] == [51, 52, 53, 54, 55, 57, 58]
    for row in data["attempts"]:
        trace, last_write = traces[row["id"]]
        target = envelope.counts(trace.target) * envelope.STEP
        measured = np.diff(envelope.counts(trace.encoder), axis=0)
        model = np.diff(envelope.counts(envelope.response(target, gain)), axis=0)
        held = np.r_[False, np.all(np.diff(target, axis=0) == 0, axis=1)][:-1]
        assert row["lastWrite"] == trace.ms[last_write]
        assert row["tail"] == measured[last_write:].size
        assert row["held"] == measured[held].size
        for key, increments in (("observed", measured), ("quiet", model)):
            assert row["heldPath"][key] == abs(increments[held]).sum()
            assert row["tailPath"][key] == abs(increments[last_write:]).sum()
        material = np.maximum(abs(measured[:-1]), abs(measured[1:])) >= 2
        same_net = measured[:-1] + measured[1:] == model[:-1] + model[1:]
        assert row["windows"]["n"] == material.size
        assert row["windows"]["material"] == material.sum()
        assert row["windows"]["exactNet"] == same_net.sum()
        for i, axis in zip(*np.nonzero(material & same_net), strict=True):
            cases.append((row["id"], envelope.AXES[axis], trace.ms[i:i+3].tolist(),
                          held[i:i+2].tolist(), measured[i:i+2, axis].tolist(),
                          model[i:i+2, axis].tolist()))
    actual = [(e["id"], e["axis"], e["times"], e["held"], e["observed"], e["quiet"])
              for e in data["quietMaterialExactNet"]]
    assert actual == cases
    assert len(cases) == 34
    assert data["attempts"][4]["tail"] == 0


def test_fixed_models_and_trigger_alignment():
    data = json.loads(REPORT.read_text())
    history = json.loads((ROOT / "artifacts/cl753_repeat_settling/holds.json").read_text())
    for tape in history:
        triggers = [t for t in data["triggers"] if t["id"] == tape["id"]]
        if tape["id"] == 56:
            assert not triggers
            continue
        assert [t["read_ms"] for t in triggers] == [
            tape["rows"][int(t["t"])]["ms"] for t in tape["applied"]]
    assert sum(t["alreadyMoving"] for t in data["triggers"] if t["event"] == 1) == 2
    for group in data["splits"].values():
        for key in data["names"][1:]:
            r = group[key]
            assert r["material"] == group["observed"]["material"] - r["misses"] + r["falseAlarms"]
    for group in data["pairsByModel"].values():
        for r in group.values():
            assert r["n"] == r["differentNet"] + r["small"] + r["materialExactNet"]
            assert r["materialExactNet"] == r["later"] + r["earlier"] + r["same"] + r["other"]
    assert [e["reversed"] for e in data["turns"]] == [["observed"], ["repeat+"], ["repeat-"]]
    tail = data["splits"]["tail"]
    assert [tail[k]["path"] for k in ("observed", "quiet", "repeat+", "repeat-")] == [43, 54, 73, 65]
