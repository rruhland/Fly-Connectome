import json
from pathlib import Path

import numpy as np

from scripts.continual import contact_closure as study
from scripts.continual import contact_closure_encoders as observed


def test_exit_velocity_identifies_transverse_spin_only_when_sticking():
    normal = np.array([0., .6, .8])
    surface = np.array([0., .04, .08])
    incoming = -1.8 * normal + np.array([.2, 0., 0.])
    spin = np.array([5., 2., -6.])
    for mu in (.2, .001):
        outgoing, ratio = study.velocity(incoming, spin, normal, surface, .08, .79, mu)
        transverse = study.transverse_spin(normal, outgoing, surface)
        tangent = outgoing - incoming - normal * ((outgoing - incoming) @ normal)
        after = spin - np.cross(normal, tangent) * (1.5 / study.BALL_RADIUS)
        expected = after - normal * (after @ normal)
        assert (ratio < 1) == (mu == .2)
        assert np.allclose(transverse, expected) == (mu == .2)


def test_scalar_keeps_surface_and_angle_change_separate():
    a = dict(outgoing=[0., .2, 1.5], surface=[0., .05, 0.], normal=[0., 0., 1.])
    b = dict(incoming=[0., .2, -1.5], lift=.15, normal=[0., .02, .9998], surface=[0., .15, .15])
    expected = .2 + 1.39 * 1.65 * .02 + .4 * .1
    np.testing.assert_allclose(study.scalar(a, b, .79), expected)
    q = np.zeros((4, 3))
    q[-1, 0] = .01
    labels = observed.component(q, [.5, 2.5], np.array([.2, .1, 0.]))
    np.testing.assert_allclose(labels["both"], 1.39 * 1.65 * .005 + .4 * .2 * .3)
    assert labels["swapped"] == labels["tilt"]


def test_replay_receipts_and_diagnostics():
    data = study.prior.read(study.ROOT / "results.json.gz")
    encoders = json.loads((study.ROOT / "encoders.json").read_bytes())
    for record in (data, encoders):
        assert study.prior.pins(map(Path, record["pins"])) == record["pins"]
    rows = data["rows"]["switch"]["prior"]
    report = study.summarize(rows)
    assert report == data["summary"]["switch"]["prior"]
    assert report["errors"]["native"]["n"] == 46
    assert report["errors"]["native"]["capped"] == [0, 0]
    assert report["errors"]["low"]["capped"] == [20, 10]
    assert report["modes"]["normal"]["reached"] == [44, 41, 5, 0, 0]
    assert report["modes"]["surface"]["reached"] == [44, 41, 4, 0, 0]
    assert sum(r["recovered"] for r in rows) == 19
    labels = observed.stats(encoders["rows"]["switch"])
    assert labels == encoders["summary"]["switch"]["all"]
    assert labels["public"]["both"]["sign"] == 41
