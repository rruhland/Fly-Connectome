"""Public readout, chronology, simulated movement and grading controls for CL2127."""
from dataclasses import replace
import gzip
import json
from unittest.mock import patch

import numpy as np
import pytest

from scripts.continual import pitch_share127 as policy, pitch_share127_train as train
from scripts.continual import pitch_share127_verify as verify, pitch_share127_screen as testbed
from scripts.continual import pitch_share127_score as audit, pitch_share127_panel as panel
from scripts.continual import pitch_share127_stress as stress

Z = (0., 0., 0.)


def command(w, evidence=policy.Evidence(), mode="carry"):
    load = policy.Load(w, evidence, mode)
    return load.read(.065, 0., Z, Z, Z, Z)


def test_direction_and_lift():
    w = np.zeros(48)
    w[24] = 5.
    s, e, q = command(w)
    assert s < 0 < q < e
    assert abs(s+e+q) < 1.e-12
    gradient = (-4.935509953355506, -5.402940663393266, -4.153562072358399)
    # Check only the local unbounded direction, never the actual reference.
    assert abs(np.dot(gradient, (s, e, q))) < .02
    w[0] = 8.
    w[24] = 0.
    assert 0 < command(w)[0] == command(w)[1] == command(w)[2]


def test_association_uses_seen_changes_only():
    w = np.zeros(48)
    w[19] = 3.
    load = policy.Load(w, policy.Evidence())
    assert load.read(0., 0., Z, Z, Z, (-2, 0, 0)) == Z
    first = load.evidence
    y = load.read(0., 0., Z, Z, Z, (3, -4, 0))
    assert first == policy.Evidence()
    assert load.evidence == policy.Evidence(20, 16, 1)
    assert y[0] > 0
    assert command(w, load.evidence) == y
    assert command(w, load.evidence, "reset") == command(w, load.evidence, "frozen") == Z
    assert command(w, load.evidence, "reverse") == tuple(-n for n in y)


def test_invalid_parameters():
    for w in [[0.]*24, [np.inf]*48]:
        with pytest.raises(ValueError):
            policy.Load(w, policy.Evidence())
    with pytest.raises(ValueError):
        policy.Load([0.]*48, policy.Evidence(), "room")
    with pytest.raises(ValueError):
        policy.Evidence().update(1, np.nan)


def test_frozen_and_reset():
    for role in ("reset", "frozen"):
        p = policy.Load([0.]*48, policy.Evidence(100, 500, 5), role)
        for speed in (0, -2, 3, -2):
            p.read(.15, -.1, Z, Z, Z, (speed, -speed, 0))
        assert p.evidence.n == (0 if role == "frozen" else 3)


def test_reaction_stress():
    rows = json.loads((train.ROOT/"reaction.json").read_bytes())
    assert len(rows["later"]["measured"]) == 6
    assert all(v[2:] == [0, 1] for v in rows["later"]["measured"])
    assert all(not r["near"] for r in rows["later"]["conditions"])
    assert stress.turns([[0, 0, 0], [-3, 1, 4], [-1, 0, 2]]) == [(1, 0, 1), (1, 2, 0)]


def test_inputs_and_limits():
    d = train.batch(2127360, 2, 3, True)
    with pytest.raises(ValueError):
        train.run(d, np.zeros(47))
    d.lens[..., 0] = -1
    with pytest.raises(ValueError):
        train.run(d, np.zeros(48))


@pytest.mark.parametrize("role", train.fit.fast.MODES)
def test_native_drive_and_reconstructed_grades(role):
    w = train.load("full")[0]
    results = verify.verify(train.batch(2127361, 2, 2, True), [w, w*0], role)
    assert results["offers"] == 8 and results["reads"] > 10


def test_training_controls_have_no_shared_association():
    models = testbed.learned()
    np.testing.assert_array_equal(models["carry"], models["share"]+models["lift"])
    np.testing.assert_array_equal(models["opposite"], models["lift"]-models["share"])
    assert not models["common"][24:].any()
    assert not np.any(models["fixed"].reshape(2, 24)[:, 19:])
    assert np.count_nonzero(models["carry"].reshape(2, 24)[:, 19:]) == 10


def test_first_offer_and_audited_receipts():
    paths = json.load(gzip.open(panel.path("desk", 0)))["trials"]
    source = json.load(gzip.open(panel.prior.ROOT/"proxy-0.json.gz"))["groups"]["ready"]
    for j, trial in enumerate(paths):
        row = trial["paths"][trial["roles"]["prior"]["index"]]
        assert row["record"] == source[j]["record"]
    first = paths[0]
    carry = first["paths"][first["roles"]["carry"]["index"]]
    reset = first["paths"][first["roles"]["reset"]["index"]]
    assert carry == reset
    policy_data = panel.Session().issue("carry", panel.prior.settings())
    with patch.object(panel.active, "Actor", policy.Actor):
        checked = panel.active.replay(carry["record"], policy_data, panel.active.Curve())
    panel.sim.verify(checked)
    attempt = checked.attempt
    earlier = policy.Evidence()
    assert panel.evidence(attempt, earlier).n > 0
    assert panel.evidence(replace(attempt, eligible=False), earlier) == earlier
    assert audit.metric(panel.room("desk", 0)[0][0], None, carry)["scores"][1] == carry["power"]


def test_motion_asymmetry():
    trial = np.array([(0, 0, 0), (3, 2, 1), (2, 0, -1), (3, -1, -3)])
    assert audit.sharp(trial) == [0, 1, 0]
    assert audit.sharp(-trial) == [0, 1, 0]


def test_effects():
    a = np.array([[1, 2, 2, 4], [0, 1, 2, 2]])
    b = np.array([[1, 1, 1, 2], [1, 2, 2, 3]])
    assert testbed.effects(a, b, 2) == dict(gain=2, loss=1, net=1, omit=-1, better=1, worse=1)
    assert testbed.effects(a, b, 0)["net"] == int((a-b).sum())


def test_secondary_tilt_intervention():
    from scripts.continual import pitch_share127_range as experiment
    a = experiment.draw(2127370, False, 2, 3)
    b = experiment.draw(2127370, True, 2, 3)
    for name in ("k", "config", "lens"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    keep = np.ones(192, dtype=bool)
    keep[[108, 121, 122, 123]] = False
    np.testing.assert_array_equal(a.p[..., keep], b.p[..., keep])
    np.testing.assert_allclose(np.linalg.norm(a.p[..., 121:124], axis=2),
                               np.linalg.norm(b.p[..., 121:124], axis=2))
    np.testing.assert_allclose(experiment.change.slope(b.p, a.p[..., 108]), a.p, atol=2.e-15)
    assert np.all(abs(np.rad2deg(b.p[..., 108])-2.5) < 4.5)


def test_secondary_training_labels():
    from scripts.continual import pitch_share127_range as experiment
    roles = experiment.load()
    assert tuple(roles) == experiment.ROLES
    assert np.any(roles["narrow"] != roles["widened"])
    np.testing.assert_array_equal(roles["reset"], roles["widened"])
    np.testing.assert_array_equal(roles["frozen"], roles["widened"])
    assert not roles["prior"].any()
