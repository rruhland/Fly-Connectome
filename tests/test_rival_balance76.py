"""CL2076. Composable movement, timing, replay identity and historical comparisons."""
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual import rival_balance76 as motor


def test_public_controller_loads_without_simulation():
    subprocess.run([sys.executable, "-c", "import sys; from scripts.continual import rival_balance76"
                    " as m; assert m.load(set())[2].shape[0] == 5; assert 'mujoco' not in sys.modules"],
                   check=True)


def test_current_ordinary_controller_compatible_and_clocked():
    from scripts.continual import rival_retarget66_current as ordinary

    class Base:
        def __init__(self):
            self.ordinary = SimpleNamespace(requests=[], recovering=False, retarget=ordinary.Memory())
            self.start = None
            self.packet = None

        def point(self):
            pass

        def cue(self, t, ref, f):
            self.finish = t
            self.branch = f

        def step(self, receipt, x, q, ref, view):
            return q

        def command(self, t, u):
            return u

    Controller = motor.extend(ordinary.extend(Base))
    with pytest.raises(ValueError):
        Controller(balance=None, response="future")
    for role in motor.ROLES:
        player = Controller(balance=(None, None, np.zeros((5, motor.arc.TRACK.TAPS))), response=role)
        player.point()
        u = np.full(5, .3)
        assert player.step(False, None, u, u, None) is u
        identity = player.ordinary.retarget
        limits = np.array([[.087]*5, [-1.]*5, [1.]*5])
        arm = SimpleNamespace(limits=limits, ref=np.zeros(5))
        high = SimpleNamespace(arm=arm, branch="high_rear", forehand=None,
                               drive=np.full((46, 5), .1))
        player.move = SimpleNamespace(tall=high)
        player.cue(11, u, "high_rear")
        assert player.high_drive.role == role
        assert player.retargeting is None
        np.testing.assert_array_equal(player.command(11, u), high.drive[0])
        with pytest.raises(ValueError):
            player.command(13, u)
        player.cue(50, u, "wait")
        assert player.command(50, u) is u and player.high_drive is None
        player.point()
        assert player.ordinary.retarget is identity


def test_lock_and_prior_learning_are_unchanged():
    from scripts.continual import rival_balance76_live as record
    assert record.LOCK in record.verify()
    weights = motor.load(set())[2]
    prior = json.loads(motor.WEIGHTS.read_bytes())
    assert prior["tracked"] == 597
    np.testing.assert_array_equal(weights, np.asarray(prior["weights"]))


def test_native_controls_and_summary():
    from scripts.continual import rival_balance76_score as analysis
    files = set()
    end, _, raw = analysis.collect(files)
    report = analysis.score(raw, analysis.known(files), end == 24)
    report["recorded"], _ = analysis.recorded(files, raw)
    with (motor.ROOT/"summary.json").open() as stream:
        result = json.load(stream)
    assert analysis.pins(result["pins"]) == result["pins"]
    assert end == 24 and len(raw) == 32
    assert report["repeated"]["n"] == 11 and report["distinct"]["n"] == 21
    for key, value in report.items():
        assert value == result[key]
    hold = report["all"]["hold"]
    assert hold["net"] == [4, 2, 6] and hold["after_best"] == [3, 1, 4]
    assert hold["paired_successor"] == 0 and hold["matched"] == 26
    assert hold["new_fallbacks"] == [[8, 2, 2]]
    assert [k for k, passed in report["checks"]["hold"].items() if not passed] == ["fallback"]
    assert not report["checks"]["both"]["kept_current"]
    assert not report["recorded_discrepancies"]
    for role in analysis.ROLES:
        r = report["all"][role]
        for key in ("changed", "different_hits", "different_wins"):
            assert not report["recorded"][role][key]
        assert r["totals"]["cad_steps"] > 0
        assert r["totals"]["credit"] == r["totals"]["current"]+r["totals"]["successor"]
        assert r["totals"]["reply"] <= r["totals"]["current"]
    for row in report["rows"]:
        if row["pulse"] is not None:
            assert row["pulse"] >= row["reviews"]["both"]["at"]


def test_screen_protects_exposure_and_delivery():
    from scripts.continual import rival_balance76_score as analysis
    detail = dict(net=[2, 0, 2], exposure_losses=[0, 1, 1], paired_successor=0,
                  attribution=dict(same_requested=dict(gain=0, loss=0)),
                  totals=dict(credit=31, stopped=0), unanswered=[],
                  new_fallbacks=[], pressure_ok=True)
    motion = {k: dict(measured=dict(jerk=110.)) for k in analysis.ROLES}
    data = dict(complete=True, all=dict(both=detail, hold=dict(totals=dict(credit=31))), approach=motion)
    assert all(analysis.screen(data, "both").values())
    detail.update(new_fallbacks=[[0, 0, 3]], pressure_ok=False)
    detail["attribution"]["same_requested"]["loss"] = 1
    result = analysis.screen(data, "both")
    assert not result["fallback"] and not result["pressure"] and not result["primary"]
