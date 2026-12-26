"""CL1484. Offline side camera evidence and interruption controls."""
import pytest

from scripts.continual.ready_evidence import Gap, cuts, describe, inspect
from scripts.continual.ready_evidence_score import stats


def frame(stamp, gap, point=True):
    return dict(stamp=stamp, point=point, ball=gap is not None, face=True, gap=gap, wrist=False)


def test_first_low_requires_rise_and_adjusts_origin():
    observer = Gap()
    for i, gap in enumerate((7, 4, 2.0, 2.1)):
        assert observer.observe(i*32, i*32+4, gap) == ()
    assert observer.low is None
    assert observer.observe(128, 132, 3.0) == ()
    assert observer.low == 2
    assert observer.observe(160, 164, .5) == ("adaptive",)
    assert observer.observe(192, 196, -.3) == ("fixed", "adaptive")
    assert observer.observe(224, 228, -.2) == ()


@pytest.mark.parametrize("stamp,blank", [(86, False), (64, True)])
def test_long_or_blank_image_breaks_descent(stamp, blank):
    g = Gap()
    g.observe(0, 5, 4)
    g.observe(32, 37, 1)
    if blank:
        g.observe(64, 65, None)
    g.observe(32+stamp, 33+stamp, 3)
    assert g.low is None


def test_reordered_or_future_images_rejected():
    g = Gap()
    g.observe(0, 5, 3)
    for t, now, gap in ((0, 10, 2), (8, 7, 1), (2, 3, float("nan"))):
        with pytest.raises(ValueError):
            g.observe(t, now, gap)


def test_read_uses_latest_frame_and_does_not_retrigger():
    rows = inspect([(0, [frame(-12, 4)]),
                    (33, [frame(1, -2, False), frame(32, 1)]),
                    (67, [frame(63, -.5, False)]),
                    (101, []),
                    (133, [])])
    assert rows[1]["ok"] and rows[1]["flags"] == ()
    assert not rows[2]["ok"] and rows[2]["raw"]
    assert rows[2]["flags"] == ("fixed",)
    assert not rows[3]["flags"] and rows[3]["raw"]
    assert rows[4]["stale"]
    assert describe(rows)["cut"] == 2
    assert describe(rows)["raw"] == 4


def test_missing_ball_never_replaced_and_clock_never_extended():
    desk = dict(cut=3, n=8, raw=5, flags=("adaptive",))
    simulated = dict(cut=9, first=dict(adaptive=7, fixed=2))
    assert cuts(simulated, desk) == dict(timed=3, adaptive=5, fixed=3, raw=5)
    desk.update(raw=8)
    simulated["first"]["adaptive"] = 2
    assert cuts(simulated, desk)["adaptive"] == 2
    simulated.update(cut=1)
    assert set(cuts(simulated, desk).values()) == {1}


def test_stress_includes_displaced_wins():
    value = stats([3, 1, 1, 2], [1, 2, 2, 2])
    assert value["gained"] == value["displaced"] == 2
    assert value["wins"] == 1 and value["losses"] == 2
    assert value["runs"] == [4, 2, 1, 0]
