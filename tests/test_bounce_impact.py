from copy import deepcopy
import json

import numpy as np
import pytest

from scripts.continual.bounce_impact import Approach, Impact, Watch, approaches, pair


class Arm:
    sign = np.ones(5)

    def pose(self,q):
        result = np.zeros((len(q),6))
        result[:,2] = q[:,1]
        result[:,5] = 1.
        return result


def trajectory():
    rows = []
    images = []
    # A ballistic descent onto z=.026 at t=.372. Exposures are 50 ms old.
    for i in range(15):
        t = i/30
        rows.append(dict(q=[0.]*6,ref=[0.]*6,issued=[0.]*6,sampled=t,ack=t+.001,late=False))
        if i>=5:
            stamp = t-.05
            dt = .372-stamp
            images.append(dict(stamp=stamp,sampled=t,stereo=True,point=[0.,0.,.026+1.8*dt-4.905*dt*dt]))
    return dict(active=.18,exchanges=rows,samples=images)


def test_causal_precontact_readout_uses_only_acknowledged_prefix():
    data = trajectory()
    a, = approaches(data,Arm())
    b, = approaches(data,Arm(),window=.046)
    assert a.issued<b.issued<.372
    assert b.contact==pytest.approx(.372)
    assert b.incoming==pytest.approx(1.8**2/19.62)
    index = next(i for i,r in enumerate(data["exchanges"]) if r["ack"]==b.issued)
    prefix = deepcopy(data)
    prefix["exchanges"] = prefix["exchanges"][:index+1]
    assert approaches(prefix,Arm(),window=.046)==[b]
    prefix["exchanges"][-1]["request"] = [999]*5
    assert approaches(prefix,Arm(),window=.046)==[b]
    prefix["exchanges"][-1]["issued"][1] = .004
    changed, = approaches(prefix,Arm(),window=.046)
    assert changed.command!=b.command and changed.delayed==b.delayed
    assert changed.motion==b.motion
    prefix["exchanges"][-1]["late"] = True
    assert not approaches(prefix,Arm(),window=.046)


def test_missing_stereo_or_inconsistent_history_cannot_train():
    data = trajectory()
    for row in data["samples"]:
        row["stereo"] = False
    assert not approaches(data,Arm())
    data = trajectory()
    for row in data["exchanges"]:
        row["ref"][0] = .1
    assert not approaches(data,Arm())
    data = trajectory()
    data["samples"][1]["stamp"] = 10
    with pytest.raises(ValueError):
        approaches(data,Arm())
    with pytest.raises(ValueError):
        Watch(Arm(),window=.2)


def test_one_observation_per_forecast_and_no_retroactive_label():
    point = Approach(.4,.45,.17,(0.,0.,0.,0.),(1.,0.,0.),(0.,0.,0.))
    assert not list(pair([point],[(.398,.2)]))
    assert not list(pair([point],[(.7,.2)]))
    assert len(list(pair([point,point],[(.45,.2)])))==1
    model = Impact()
    initial = model.forecast([point])
    model.learn([point],[])
    assert model.count==0
    model.learn([point],[(.46,.2)])
    assert initial==[.16]
    assert model.count==1 and .16<model.forecast([point])[0]<.2
    assert point.features("delayed")[6]==0
    assert point.features("full")[6]==1


def test_shadow_store_scores_before_learning_and_isolates_comparisons(tmp_path,monkeypatch):
    from scripts.bouncing import impact_memory as memory
    x = Approach(.4,.45,.17,(0.,0.,0.,0.),(1.,0.,0.),(0.,0.,0.))
    monkeypatch.setattr(memory,"approaches",lambda *a,**kw:[x])
    monkeypatch.setattr(memory,"optical",lambda *a:[(.46,.21)])
    data = dict(summary=dict(role="pan",demo=False),roll=0.)
    store = tmp_path/"impact.json"
    def record(n):
        path = tmp_path/f"{n}.json"
        path.write_text(json.dumps(data))
        return path
    arm = Arm()
    first = memory.remember(record(1),arm,store)
    assert first["previous"]==0 and first["learned"]==1
    assert first["adaptive_mae_mm"]==first["frozen_mae_mm"]
    assert memory.remember(record(1),arm,store)==first
    snapshot = store.read_bytes()
    assert memory.remember(record(2),arm,store,comparison=True)==first
    assert store.read_bytes()==snapshot
    data["summary"]["role"] = "sweep"
    second = memory.remember(record(3),arm,store)
    assert second["previous"]==1 and second["learned"]==1
    assert second["adaptive_mae_mm"] < second["frozen_mae_mm"]
    with pytest.raises(ValueError,match="order"):
        memory.remember(record(1),arm,store)
    data["summary"]["demo"] = True
    with pytest.raises(ValueError,match="physical"):
        memory.remember(record(4),arm,store)


def test_augmented_prior_must_be_finite_and_positive_definite():
    from scripts.bouncing.impact_memory import decode, encode
    data = encode(Impact("feedback"))
    data["gram"][0][0] = -1.
    with pytest.raises(ValueError):
        decode(data)
