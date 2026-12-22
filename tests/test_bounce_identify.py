import json
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing import identify


def test_host_timing_and_gaps():
    rows = [dict(sampled=t,q=[t]*6) for t in [0,.04,.18]]
    frames = [dict(stamp=t,blade=[1,2]) for t in [-.1,0,.02,.09,.18,.21]]
    pairs = identify.correspondences(rows,frames)
    assert [p[0] for p in pairs] == [0,.02,.18]
    np.testing.assert_allclose(pairs[1][1],[.02]*5)
    with pytest.raises(ValueError):
        identify.correspondences(rows[::-1],frames)


def test_single_axis_excitation():
    q = np.zeros(5)
    ref = q.copy()
    stimulus = identify.Excite(3,q,[[-1,1]]*5)
    positions = []
    for _ in range(72):
        ref += stimulus(q,ref)*5.2/60
        positions.append(ref.copy())
    assert np.max(abs(np.array(positions))) <= .04
    assert np.all(np.ptp(positions,axis=0)[[0,1,2,4]]==0)
    assert np.ptp(positions,axis=0)[3] > .06


def test_partial_record_on_interruption(monkeypatch,tmp_path):
    class Session:
        def __init__(self,*args):
            self.log = []
        def cycle(self,learner,probe,deadline):
            self.log.append(dict(sampled=3.0))
            raise KeyboardInterrupt
        def hold(self):
            held.append(True)

    held = []
    cart = SimpleNamespace(q_from_raw=lambda _:np.zeros(6),
                           context=lambda:dict(joint_limits=[[-1,1]]*6))
    model = SimpleNamespace(n=0)
    monkeypatch.setattr(identify,"build",lambda *_:(None,SimpleNamespace(player=None)))
    monkeypatch.setattr(identify,"Issued",lambda _: SimpleNamespace(model=model))
    monkeypatch.setattr(identify,"Session",Session)
    with pytest.raises(KeyboardInterrupt):
        identify.record(None,SimpleNamespace(holding_targets={}),cart,None,0,demo=True,root=tmp_path)
    data = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert held == [True]
    assert data["failure"]=="KeyboardInterrupt"
    assert data["exchanges"] == [dict(sampled=3.)] and data["frames"] == {}


def test_fit_only_measured_motion():
    rows, frames = [], []
    for i in range(90):
        q = np.sin(i*.22)*.035
        rows.append(dict(start=i/30,sampled=i/30,ack=i/30+.01,q=[q]+[0.]*5))
        frames.append(dict(stamp=i/30,blade=[50+180*q,200-60*q]))
    stats = identify.analyze(dict(demo=False,exchanges=rows,frames=dict(table=frames)))
    assert stats["table"]["rank"] == 1
    assert stats["table"]["test_pixels"] < .01
    assert stats["table"]["still_pixels"] > 2
