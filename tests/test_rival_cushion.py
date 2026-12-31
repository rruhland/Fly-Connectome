"""CL2016. First intervention, lag compensation and pressure reissue."""
import json

import numpy as np
import pytest

from scripts.continual import rival_cushion as arm, rival_cushion_sustain as sustain
from scripts.continual import rival_cushion_score as score, rival_cushion_trial as trial


class Face:
    def pose(self, q):
        pose = np.tile([0., -1.22, .81, 1., 0., 0.], (len(q), 1))
        pose[:, 2] += q[:, 1]
        return pose


MODEL = Face(), np.zeros(3)
LIMITS = np.array([[.08]*5, [-1.]*5, [1.]*5])


@pytest.mark.parametrize("role", arm.ROLES)
def test_no_changes_above_floor_then_weighted_support(role):
    q = np.array([0., .1, 0., 0., 0.])
    actor = arm.Lift(MODEL, LIMITS, q, role)
    request = np.zeros(5)
    np.testing.assert_array_equal(actor.issue(q, q, request), request)
    assert not actor.started
    q[:] = 0.
    actor.previous = q.copy()
    ref = q.copy()
    for expected in (.006*.4, .018*.4+.006*.4, .031*.4+.018*.4+.006*.2):
        action = actor.issue(q, ref, request)
        assert actor.started and max(abs(action)) <= .8
        ref += LIMITS[0]*action
        np.testing.assert_allclose(ref, expected*np.array([0., -1.65, -1.90, -1.06, 0.]))


def test_lag_prevents_raising_too_far_above_the_requested_blade():
    q = np.array([0., .10, 0., 0., 0.])
    u = np.zeros(5)
    lead, soft = (arm.Lift(MODEL, LIMITS, q, role) for role in ("lead", "soft"))
    assert lead.issue(q, u, u)[2] < 0.
    np.testing.assert_array_equal(soft.issue(q, u, u), u)
    assert soft.started


def test_deep_lift_disables_the_lag_discount_until_the_next_drive():
    q, ref, u = np.zeros((3, 5))
    actor = sustain.Sustained(MODEL, LIMITS, q)
    for _ in range(3):
        ref += LIMITS[0]*actor.issue(q, ref, u)
        assert actor.role == "soft"
    assert actor.value > .024
    for _ in range(24):
        q[1] = .14
        ref[1] = .13
        actor.issue(q, ref, u)
        assert actor.role == "lead"
    assert sustain.Sustained(MODEL, LIMITS, q).role == "soft"
    with pytest.raises(ValueError):
        sustain.Sustained(MODEL, LIMITS, q, "unknown")


def test_selection_and_both_pressure_reissues():
    files = set()
    assert trial.selected(files) == sustain.live.ROLE == "soft"
    assert all(trial.transfer.PRESSURE not in p.parents and trial.transfer.CONFIRM not in p.parents
               for p in files)
    for path in (score.first.OUT, score.PARITY):
        data = json.loads(path.read_bytes())
        rows = [r for panel in data["panels"].values() for r in panel]
        assert len(rows) == 48 and sum(r["total"] for r in rows) == 45436
        assert max(r["peak"] for r in rows) < 1.e-9
        assert sum(r["corrected_window"] for r in rows) == 1035
        assert sum(r["tail"] for r in rows) == 22


def test_archives_motion_and_costs():
    saved = json.loads(score.OUT.read_bytes())
    data = score.analyze()
    assert saved.pop("cpu") > 0 and data.pop("cpu") > 0
    assert data == saved and data["checks"] == 792
    assert data["next"]["totals"]["soft"]["overlap"] == [[5, 0, 7]]
    for panel in ("development", *trial.transfer.PANELS):
        d = data[panel]
        before, after = d["totals"]["stock"], d["totals"]["sustain"]
        assert not after["overlap"] and not after["vs_recorded"]["displaced"]
        assert not after["vs_stable"]["displaced"] and after["stable"] >= before["stable"]
        motion = d["drive"]
        assert motion["sustain"]["issued"]["jerk"] < motion["rim"]["issued"]["jerk"]
        assert .97 <= motion["sustain"]["measured"]["rms"]/motion["stock"]["measured"]["rms"] <= 1.03
        for kind in ("issued", "measured"):
            assert len({a[kind]["ticks"] for a in motion.values()}) == 1
    assert data["development"]["totals"]["sustain"]["stable"] == 12
    assert data["settle"]["totals"]["sustain"]["vs_recorded"]["gains"] == [[22, 0, 7]]
