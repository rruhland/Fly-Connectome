"""CPU-only image fixtures. No physical source or environment interaction."""
import numpy as np
import pytest

pytest.importorskip("cv2")

from scripts.continual import desk_evidence_render as render


def test_same_motion_and_only_the_substitute_changes():
    sample = [render.desk_cameras.Frame(np.array([0., .005, .16-.003*j]), np.zeros(3), np.eye(3))
              for j in range(3)]
    changes = dict(render.substitutions(sample))
    for i, f in enumerate(sample):
        assert changes["empty"][i].ball is None
        np.testing.assert_allclose(changes["still"][i].ball, sample[1].ball)
        for k, sign in (("near", 1), ("far", -1)):
            assert changes[k][i].base is f.base
            np.testing.assert_allclose(changes[k][i].ball-f.ball, [.04*sign, 0, 0])
        assert f.ball[0] == 0.


def test_no_missing_midpoint_imputation():
    p = render.desk_cameras.Frame(None, np.zeros(3), np.eye(3))
    with pytest.raises(ValueError, match="midpoint"):
        list(render.substitutions([p]))


def test_current_slot_never_teaches_or_supplies_its_own_search(monkeypatch):
    r = render.Trial(123)
    im = np.zeros((60, 80, 3), np.uint8)
    x = [30., 20., 5.]
    monkeypatch.setattr(render, "ordinary", lambda *_: tuple(x))
    for i in range(5):
        r.update(i*.03, {"genuine": im})
    histories = {k: render.snapshot(eye) for k, eye in r.eyes.items()}
    x[1] += 10.
    bank = {k: im for k in render.study.KINDS}
    r.update(.15, bank)
    assert r.trials[0]["exclude"] == r.trials[0]["previous_centers"]
    assert r.trials[0]["exclude"]["forecast"] is None
    r.update(.18, bank)
    assert r.trials[1]["exclude"]["forecast"] is None
    assert r.trials[1]["previous_centers"]["forecast"] is not None
    for k, eye in r.eyes.items():
        assert histories[k] == render.snapshot(eye)


def test_streak_can_reuse_size_when_center_changes():
    image = np.zeros((160, 160, 3), np.uint8)
    image[55:116, 63:98] = (14, 120, 235)
    prior = (80., 40., 18.48)
    recovered = render.desk_marks.Streak.recover(image, prior)
    assert recovered[1] > prior[1] and recovered[2] == prior[2]
