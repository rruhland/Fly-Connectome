"""CL2031. Evidence chronology and independent geometry checks."""
import json
import numpy as np
import pytest

from scripts.continual import pitch_field as score, pitch_field_report as report
from scripts.continual import pitch_field_run as dev
from scripts.continual import field_court as c


def flight():
    samples = np.zeros((9, 26))
    samples[:, c.LIVE] = 1.
    samples[:, c.NORMAL] = [0., 0., 1.]
    samples[[0, 2, 6], c.CLOSING] = 1.2
    samples[:, 14] = .026+np.array([0., .1, 0., .06, .02, .01, 0., .03, .11])
    samples[:, 8] = [0., 0., 0., .03, -.04, 0., 0., -.03, 0.]
    return samples


def test_separate_peak_times_do_not_count():
    a = flight()
    values = score.common_heights(a, c)
    assert values[1] == pytest.approx((.06, .03))
    assert score.streak([[.1]]*3, values, .045) == 0
    a[3, 8] = .01
    assert score.streak([[.1]]*3, score.common_heights(a, c), .045) == 2


def test_signed_normal_and_contact_origin():
    a = flight()
    a[3, c.NORMAL] = [.6, 0., .8]
    a[3, 12] = .04
    assert score.common_heights(a, c)[1][1] == pytest.approx(.04*.6+.056*.8-.026)


def test_expiry_and_loss():
    a = flight()
    a[-1, c.LIVE] = 0.
    assert score.common_heights(a, c)[-1][1] == pytest.approx(.03)
    assert score.common_heights(a[:-1], c)[-1][1] == pytest.approx(.03)
    assert score.common_heights(a[:0], c) == []


def test_missing_context_cannot_learn():
    rows = [{"reading": p} for p in (1, None, 2, None, 3)]
    assert score.rotate(rows) == {0: 2, 2: 4, 4: 0}
    assert score.rotate(rows[:2]) == {}


def test_restored_mount_varied_phase_and_jitter():
    a, b, restored = [dev.lenses(1, j)._streams for j in (0, 5, 6)]
    for i in range(2):
        assert a[i].rig == restored[i].rig != b[i].rig
        assert a[i].cfg == restored[i].cfg != b[i].cfg
        assert a[i].next != restored[i].next
        assert 0 < a[i].cfg.jitter_s < b[i].cfg.jitter_s


def test_labels_do_not_change_launch():
    for i in range(dev.GROUPS):
        p, q = dev.room(i, "early"), dev.room(i, "desk")
        assert not p[:, 106].any()
        q[:, 106] = 0.
        np.testing.assert_array_equal(p, q)
        assert np.unique(p[:, 117]).size == 8


@pytest.mark.parametrize("body", report.BODIES)
def test_checkpoint_update_provenance(body):
    rows, _ = report.read(body)
    # Reconstruct every state transition from the chosen public reading only.
    for key, h in rows.items():
        for r in h:
            actor = dev.live.prior.player("curve")
            actor.restore(r["before"])
            if r["source"] is not None:
                origin = h[16*r["j"]+r["source"]]
                assert origin["j"] == r["j"]
                actor = dev.live.prior.advance(actor, {"reading": origin["reading"]})
            assert actor.save() == r["after"]
            if r["j"] == 0:
                matched = rows[key.split("_")[0]+"_frozen"][r["i"]]
                assert r["command"] == matched["command"]
                assert r["observed_pitch"] == matched["observed_pitch"]


def test_report_and_lock():
    dev.locked()
    data = json.loads((report.ROOT / "summary.json").read_bytes())
    assert report.decision(data) == data["decision"]
    assert not data["decision"]["passed"]["transfer"]
    row = data["same"]["phases"]["all"]["static_online"]
    assert row["power"][0] == 156
    assert row["combined"][1:4] == [59, 27, 19]
    assert row["combined50"][2] == 24


def test_signed_timing_is_causal():
    from scripts.continual import pitch_field_timing as estimate
    k = np.full((2, 3, 11), .8)
    k[0, :, :2] = [.1, .5]
    k[1, :, :2] = [.2, .6]
    targets = np.array([[1., -1., 0.], [1., 1., 0.], [1., 3., 2.]])
    base, slope = estimate.prediction(targets, k)
    prefix = estimate.prediction(targets[:2], k)
    np.testing.assert_array_equal(base[:2], prefix[0])
    np.testing.assert_array_equal(slope[:2], prefix[1])
    assert not slope[:, 1].any() and slope[2, 2] > 0.
    assert estimate.estimate(base, slope, base+slope*.5) == pytest.approx(.5)
    assert estimate.estimate(base, slope, base-3*slope) == pytest.approx(-1.)
    assert estimate.estimate(base, slope*0., base) is None


def test_partial_updates_keep_other_statistics():
    from scripts.continual import pitch_field_once as once
    entries = report.read("same")[0]["static_online"]
    row = next(r for r in entries if r["before"]["count"] and r["reading"] is not None)
    for role, keys in (("static_body", ("information", "rhs")), ("static_optical", ("body",))):
        actor = dev.live.prior.player("curve")
        actor.restore(row["before"])
        learned = once.step(role, actor, row["reading"]).save()
        assert all(learned[k] == row["before"][k] for k in keys)
        assert learned["count"] == row["before"]["count"]+1
