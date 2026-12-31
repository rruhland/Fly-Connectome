"""CL2010. Public support near an edge and the separate native geometry checks."""
import json

import numpy as np
import pytest

from scripts.continual import rival_floor as policy, rival_floor_hold as hold
from scripts.continual import rival_floor_shadow as shadow, rival_floor_score as score
from scripts.continual.rival_floor_score import dev, native, transfer


class Face:
    def __init__(self, y, z):
        self.y = y
        self.z = z

    def pose(self, q):
        return np.broadcast_to([0., self.y, self.z, 1., 0., 0.], (len(q), 6))


LIMITS = np.array([[.08]*5, [-1.]*5, [1.]*5])


def test_gap_includes_edge_and_face_thickness():
    poses = np.array([[0., -1., .85, 1., 0., 0.], [0., -1., .85, 0., 0., 1.],
                      [0., -1.5, .75, 1., 0., 0.], [0., -1.5, .75, 0., 1., 0.]])
    np.testing.assert_allclose(policy.gap(poses, np.zeros(3)), [.014, .084, .054, .124])
    np.testing.assert_allclose(policy.gap(poses, np.array([0., .076, .005])),
                               [.019, .089, -.022, .048])


def test_transition_has_no_step_in_slope():
    width = .011
    x = np.linspace(-width*2, width*2, 1001)
    lift = np.array([policy.support(a) for a in x])
    assert policy.support(-width) == 0. and policy.support(width) == width
    assert np.min(np.diff(lift)) >= 0.
    np.testing.assert_allclose(np.gradient(lift, x), np.clip((x+width)/(2.*width), 0., 1.), atol=.001)


def test_expanded_edge_shares_lift_before_releasing():
    face = Face(-1.49, .79)
    model = face, np.zeros(3)
    q, ref, request = np.zeros((3, 5))
    with pytest.raises(ValueError):
        hold.controller(model, LIMITS, q, "invalid")
    previous = hold.controller(model, LIMITS, q, "shared")
    np.testing.assert_array_equal(previous.issue(q, ref, request), request)
    chosen = hold.controller(model, LIMITS, q, "rim")
    for k in range(12):
        rate = chosen.issue(q, ref, request)
        if k == 0:
            np.testing.assert_allclose(rate, np.array([0., -1.65, -1.90, -1.06, 0.])*.006/.08)
        assert np.max(abs(rate)) <= .8
        ref = ref+LIMITS[0]*rate
        np.testing.assert_allclose(ref, chosen.offset)
    face.z = 1.2
    for k in range(16):
        ref += LIMITS[0]*chosen.issue(q, ref, request)
    np.testing.assert_allclose(ref, 0., atol=1.e-12)
    assert chosen.lift == 0. and not chosen.offset.any()


@pytest.mark.parametrize("role", dev.ROLES)
def test_passthrough_and_reference_limits(role):
    face = Face(-1.2, 1.1)
    q = np.zeros(5)
    ref = np.full(5, -.97)
    request = np.full(5, -.8)
    actor = hold.controller((face, np.zeros(3)), LIMITS, q, role)
    np.testing.assert_array_equal(actor.issue(q, ref, request), request)
    face.z = .765
    for _ in range(7):
        u = actor.issue(q, ref, request)
        assert np.max(abs(u)) <= .8
        ref = np.clip(ref+LIMITS[0]*u, -1., 1.)
        np.testing.assert_allclose(ref-actor.offset, -1., atol=1.e-12)


def test_correction_consumes_only_current_request_and_observations():
    face = Face(-1.47, .80)
    model = face, np.zeros(3)
    q = np.zeros(5)
    tape = np.zeros((46, 5))
    changed = tape.copy()
    changed[6:] = .55
    tasks = [dev.pilot.Task(model, LIMITS, q, "rim", u, 9, factory=hold.controller)
             for u in (tape, changed)]
    for k in range(6):
        np.testing.assert_array_equal(tasks[0](k, q, q), tasks[1](k, q, q))
    assert not np.array_equal(tasks[0](6, q, q), tasks[1](6, q, q))
    for task in tasks:
        np.testing.assert_array_equal(task(9, q, q), q)


def test_observation_added_after_single_step_and_bounded():
    line = "mj_step(model, d);"
    src = "double* approaches) {"+line+"}"
    observed = shadow.trace(src)
    assert observed.count(line) == 1 and observed.index(line) < observed.index("std::copy(")
    assert "offset+model->nq <= capacity" in observed
    with pytest.raises(AssertionError):
        shadow.trace(src+line)


def test_freeze_excludes_other_archives():
    files = set()
    assert transfer.selected(files) == "rim"
    assert all(transfer.PRESSURE not in p.parents and transfer.CONFIRM not in p.parents for p in files)
    data = native.read(dev.DEV)
    assert dev.rank(data["rows"], "rim")[:3] == [12, 11, 10]
    assert dev.rank(data["rows"], "observed")[:3] == [12, 10, 10]
    for row in data["rows"]:
        before = row["results"]["stock"]
        for role, k in row["first"].items():
            after = row["results"][role]
            np.testing.assert_allclose(before["tape"][:k], after["tape"][:k], atol=1.e-9)
            assert k < row["count"]


def test_archives_and_displacements():
    data = score.analyze()
    stored = json.loads(score.OUT.read_bytes())
    assert stored.pop("cpu") > 0. and data.pop("cpu") > 0.
    assert data == stored
    first, second, third = (data[k] for k in ("development", "settle", "next"))
    assert first["mismatch"] == [[23, 0, 3]]
    assert first["totals"]["rim"]["vs_recorded"]["displaced"] == [[17, 0, 14]]
    assert first["totals"]["rim"]["vs_stable"]["displaced"] == [[10, 0, 1], [17, 0, 14]]
    assert second["recorded_awards"] == second["totals"]["rim"]["stable"] == 3
    assert third["mismatch"] == [[5, 0, 7]]
    assert third["totals"]["rim"]["vs_recorded"] == dict(gains=[[10, 0, 8]], displaced=[])
    assert len(third["prior"]) == 3
    for panel in ("development", *transfer.PANELS):
        report = data[panel]
        assert report["graded"]+report["bypassed"] == report["screened"]
        for window in ("approach", "drive"):
            for kind in ("issued", "measured"):
                assert report[window]["rim"][kind]["ticks"] == report[window]["stock"][kind]["ticks"]


def test_pressure_hook_uses_only_current_low_or_wide_drive(monkeypatch):
    from scripts.continual import rival_floor_live as live
    face = Face(-1.49, .79)
    actor = live.Controller.__new__(live.Controller)
    actor.optical = face, np.zeros(3)
    actor.limits = LIMITS
    actor.q, actor.ref, actor.previous_q = np.zeros((3, 5))

    def cue(who, t, ref, f):
        who.finish = t
        who.branch = f

    monkeypatch.setattr(live.pressure.Controller, "cue", cue)
    monkeypatch.setattr(live.pressure.Controller, "command", lambda who, t, u: u)
    u = np.zeros(5)
    for branch in ("high", "wide", "low", "rejoin"):
        actor.cue(14, actor.ref, branch)
        response = actor.command(14, u)
        assert bool(response.any()) == (branch in ("wide", "low"))
        np.testing.assert_array_equal(actor.command(60, u), u)


def test_pressure_reissue_windows():
    from scripts.continual import rival_floor_reissue as check
    proof = json.loads(check.OUT.read_bytes())
    assert proof["pins"] == native.pins(proof["pins"])
    for panel in ("next", "earlier"):
        logs = proof["panels"][panel]
        assert len(logs) == 24 and max(r["peak"] for r in logs) < 1.e-9
        expected = native.read(transfer.ROOT/f"{panel}.json.gz")["rows"]
        window = sum(min(r["count"], len(r["results"]["rim"]["q"])) for r in expected)
        assert sum(r["corrected_window"] for r in logs) == window
        assert sum(r["tail"] for r in logs) == sum(r["count"] for r in expected)-window
