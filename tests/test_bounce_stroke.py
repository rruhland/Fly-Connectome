from types import SimpleNamespace
import json

import numpy as np
import pytest

from scripts.bouncing.desk_score import CL694, HOME, build, start
from scripts.bouncing.practice import Replay, replay, save
from scripts.bouncing.sandbox_demo import SANDBOX
from scripts.continual.bounce_stroke import lead, start_earlier


def test_lead_uses_only_early_travel_and_preserves_optical_deadline():
    player = SimpleNamespace(tick=3,deadline=6.)
    player.read = lambda q:player.deadline
    start_earlier(player,lead(.5))
    assert player.read(None)==4.5 and player.deadline==6.
    player.tick = 5
    assert player.read(None)==5. and player.deadline==6.
    player.tick = 7
    assert player.read(None)==6.
    player.tick,player.deadline = 9,14.
    assert player.read(None)==14.
    assert lead(0.)==3. and lead(1.)==0.
    with pytest.raises(ValueError):
        start_earlier(player,np.nan)
    with pytest.raises(ValueError):
        lead(-.1)


@pytest.fixture(scope="module")
def desk():
    if not (SANDBOX/"tests/bridge_fake.py").is_file():
        pytest.skip("Requires Sandbox fixture")
    model = CL694()
    return model,build(model,HOME,"reset")[0].motor.__self__.player.arm


def held(desk,*,origin=True,advance=0.):
    model,arm = desk
    now = [0.]
    trial = start(model,arm,HOME,"pan",True,[410,375,85],now)
    trial.start_stroke(origin=origin,advance=advance)
    trial.use_follow_through()
    trial.pitch_weight = 0.
    q = HOME+np.deg2rad([.18,.79,1.32,.79,-.26])
    trial.session.follower.bus.values["Present_Position"] = trial.session.cart.raw_from_q(q.tolist()+[0.])
    data = dict(table=[],arm=[])
    def step(y):
        now[0] += 1/30
        mark = None if y is None else [410,y,22]
        for key in data:
            data[key].append(dict(mode="auto",stamp=now[0]-.01,fast=True,
                                  ball=mark,blade=[410,375]))
        return trial.cycle(data,now[0]+.05)
    for _ in range(6):
        assert not step(142)["wrote"]
    return trial,step


def test_no_phantom_request_when_first_flight_is_unavailable(desk):
    trial,step = held(desk)
    bus = trial.drop.policy.motor.__self__
    np.testing.assert_array_equal(bus.sent,trial.drop.player.ref)
    assert np.max(abs(bus.sent-trial.home))>np.deg2rad(1.)
    assert trial.drop.learner.export().updates==0
    trial.drop.player.flight.update = lambda *args:None
    row = step(160)
    assert trial.active is not None and trial.drop.player.deadline is None
    np.testing.assert_array_equal(row["issued"],row["ref"])
    np.testing.assert_allclose(trial.drop.learner.expected,trial.home)
    assert trial.drop.learner.export().updates==0


@pytest.mark.parametrize("advance",[0.,2.5])
def test_origin_replay_uses_actual_acknowledgements(desk,advance,tmp_path):
    trial,step = held(desk,advance=advance)
    for y in (161,193,237,285,341):
        step(y)
    assert trial.drop.learner.export().updates>0
    assert any(r["issued"][3]<trial.home[3] for r in trial.session.log)
    np.testing.assert_allclose(trial.drop.learner.expected,trial.session.log[-1]["issued"][:5])
    path = save(trial,"Demo",demo=True,root=tmp_path)
    model,_ = desk
    data = json.loads(path.read_bytes())
    assert data["stroke"]==dict(profile="stroke1",origin=True,advance=advance)
    assert replay(model,path)["verified"]==len(trial.session.log)
    data["stroke"]["origin"] = False
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match="Proposal mismatch"):
        replay(model,path)
    data["stroke"]["origin"] = "yes"
    with pytest.raises(ValueError,match="Invalid stroke profile"):
        Replay(model,data)
