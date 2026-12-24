"""CL839 public signals, original JS readout and fixed-command comparison."""
from hashlib import sha256
import json
import subprocess

import numpy as np

from scripts.continual import excess_motion as study


def evidence():
    return json.loads((study.ROOT / "results.json").read_text())


def test_only_past_motion_is_a_feature():
    # One count of movement followed by a partial reversal. First issued change
    # is known before the first encoder interval, the other writes are unknown.
    def first(dq, later):
        du = np.zeros((4, 3))
        du[0, 0], du[1:, 0] = 1, later
        change = np.zeros_like(du)
        change[:, 0] = dq
        gaps = study.native.previous((du-change).cumsum(0))
        x, y = study.examples(study.native.signals(du, change, gaps, 2.), 3)
        return x[0], y[0, 1]

    x, y = first([1., -.5, 0., 0.], 0.)
    x2, y2 = first([.5, .5, .5, .5], 1.)
    np.testing.assert_array_equal(x, [.5, 0., 0., 0., 0., 0.])
    np.testing.assert_array_equal(x2, x)
    assert y == .5 and y2 == 0.


def test_effect_uses_controller_units_and_fractional_clock():
    src = study.source_parameters()
    assert src == evidence()["parameters"]
    read = dict(h=2.75, weights=np.random.default_rng(839).normal(size=(3, 8)).tolist())
    script = """
    const {weights, h} = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
    const {lever} = require('./scripts/continual/face_response.cjs');
    const {derivative} = require('./scripts/continual/face_policy.cjs');
    const {effects} = require('./scripts/continual/joint_moments.cjs');
    const taps = require('./artifacts/cl758_table_tool/prior.json').map(derivative);
    const rows = weights.map((w,i) => {
        const speed = taps.map(t => {
            const z = Array.from({length:w.length+t.length-1}, (_,k) =>
                t.reduce((s,v,j)=>s+v*(w[k-j]??0),0));
            return effects(z,h)[1]*lever[i]*.030/.032;
        });
        return [effects(w,h)[0]/.35,...speed];
    });
    console.log(JSON.stringify(rows));
    """
    expected = json.loads(subprocess.check_output(["node", "-e", script], input=json.dumps(read), text=True))
    np.testing.assert_allclose(study.effect(read, src), np.array(expected).T, atol=1e-12, rtol=0)


def test_later_receipts_and_excess():
    counts = np.zeros((6, 5), dtype=int)
    counts[2:, 1] = [8, 12, 20, 20]
    changed = study.alternative(counts, 1, np.array([-4, 0, 0]))
    np.testing.assert_array_equal(changed[:, 1], [0, -4, 4, 12, 20])
    assert counts[2, 1] == 8
    # Only pitch axes over the last three intervals count. Reversing by 4
    # adds 8 units to path minus absolute net displacement.
    changed[:, 0] = [0, -4, 0, -4, 0]
    changed[2, 1] = -8
    np.testing.assert_array_equal(study.cost(changed[None]), [8.])


def test_saved_observation_and_fixed_command_contrasts():
    data = evidence()
    for path, digest in data["hashes"].items():
        if ":" not in path:
            assert sha256(study.Path(path).read_bytes()).hexdigest() == digest
    obs = data["observations"]["rows"]
    assert len(obs) == 24
    assert all(r["table_desk"]["current"]["excess"] > r["table_desk"]["omit"]["excess"] for r in obs)
    assert len(data["rows"]) == 24
    assert sum(r["wait"] for r in data["rows"]) == 6
    assert data["results"] == study.summary(data["rows"])
    fixed = [t for offer in data["rows"] for r in offer["reads"] for t in r["trials"] if t["unchanged"]]
    improving = [t["actual"] for t in fixed if t["score"] < 0]
    assert len(fixed) == 258 and len(improving) == 89
    assert sum(v < -1e-8 for v in improving) == 18
    assert sum(v > 1e-8 for v in improving) == 38
    assert abs(sum(improving) - 1.065092748642296) < 1e-9
