from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.fixture_score import fixture
from scripts.bouncing.lane_audit import geometry
from scripts.bouncing.lane_score import record
from scripts.bouncing.plate_score import DT, RELEASE, World
from scripts.continual.bounce_recenter import Recenter, opening
from scripts.continual.bounce_reserve import Reserve
from scripts.continual.bounce_window import Window


def bank(mass):
    # Same joint basis and probe for both cases. Only the response probabilities differ.
    speeds = np.array([[[.054,.054,.2],[0.,0.,0.]]]*3)
    p = np.broadcast_to(mass,(3,))
    return SimpleNamespace(speeds=speeds,response_weights=lambda:np.stack([p,1.-p]))


def test_only_learned_proximal_travel_sets_opening():
    assert opening(bank(0.),"defer")==0.
    assert opening(bank([0.,0.,1.]),"defer")==0.
    assert opening(bank(1.),"defer")==pytest.approx(1.)
    assert opening(bank(1.),"fixed")==opening(bank(0.),"fixed")
    assert opening(bank([1.,0.,0.]),"defer")==pytest.approx(.25)
    assert opening(bank([0.,1.,0.]),"swap")!=opening(bank([0.,1.,0.]),"defer")


@pytest.mark.parametrize("gap",[.033,.080])
def test_one_exchange_and_no_late_catchup(monkeypatch,gap):
    now = [10.]
    monkeypatch.setattr(Reserve,"__call__",lambda self,action,*args:action)
    policy = Recenter(bank(1.),SimpleNamespace(),np.zeros(3),lambda:now[0],[],[],mode="defer")
    policy.start_time = now[0]
    a = np.array([.15,-.3,.07,-.56,-.2])
    empty = np.zeros(5)
    def act(x):
        return policy(x,empty,np.ones(5),.7)
    np.testing.assert_allclose(act(a),[.15,0.,.07,-.56,-.2],atol=1.e-10)
    now[0] += gap
    expected = [0.,-.3,0.,0.,0.] if gap<.06 else empty
    np.testing.assert_allclose(act(empty),expected)
    now[0] += .033
    np.testing.assert_array_equal(act(empty),empty)
    np.testing.assert_array_equal(a,[.15,-.3,.07,-.56,-.2])


def test_deferred_proposal_learns_from_actual_acknowledgement_only():
    home = np.zeros(5)
    limits = np.tile([-1.,1.],(5,1))
    bank = Window(home,limits,np.full((3,5),-.3))
    now = [1.]
    follow = SimpleNamespace(samples=[],seen=False)
    p = Recenter(bank,follow,np.zeros(3),lambda:now[0],[],[],mode="defer")
    stride = np.full(5,.02)
    bank.observe(home,home)
    action = np.array([0.,-.7,-.6,-.3,0.])
    first = p(action,home,stride,0.)
    assert first[1]>action[1] and first[2]>action[2]
    reference = np.zeros(5)
    reference[3] = -.002
    bank.acknowledge(reference)
    now[0] += .033
    bank.observe(home,reference)
    p(home,reference,stride,0.)
    np.testing.assert_allclose(p.lift,[0.,0.,-.1])
    assert p.adjustments==[0,33]


def test_lane_observation_keeps_terminal_miss():
    home = np.zeros(5)
    arm = SimpleNamespace(tangent=lambda _:np.zeros((3,5)))
    world = World(arm,home,np.random.default_rng(5))
    world.mount[:] = 0.
    world.ball[:] = (.025,-.080,.026)
    world.v[:] = (0.,0.,-.5)
    lane = record(world)
    world.advance(RELEASE+DT,home)
    assert world.finished=="edge" and world.events==[]
    assert len(lane)==1 and lane[0]["edge"]
    assert lane[0]["offset"]==[-80.,25.]
    assert geometry([dict(end="edge",hits=[],adjustments=[],lane=lane)])["attempts_2"]==0


def test_score_keeps_off_edge_landings_in_center_error():
    hit = dict(edge=False,tilt=[10,20],velocity=[-100,30],offset=[18.,24.])
    miss = dict(edge=True,offset=[-90.,15.])
    r = dict(end="edge",hits=[{},dict(rise=45.)],lane=[hit,hit,miss],adjustments=[])
    s = geometry([r,dict(r,hits=[{}],lane=[hit,miss])])
    assert s["pitch_miss_3_high"]==s["miss_3_high"]==s["attempts_3_high"]==1
    assert s["attempts_2"]==2 and s["inner_2"]==1 and s["offset_2_mm"]>60.
    with pytest.raises(ValueError,match="Unmatched lane"):
        geometry([dict(r,lane=[hit,hit])])


@pytest.mark.parametrize("key",["prior","relative","opposite","level","fixed","flat"])
def test_fixture_preserves_translation_and_incoming_ball(key):
    arm = SimpleNamespace(tangent=lambda _:np.eye(3,5))
    w = World(arm,np.zeros(5),np.random.default_rng(7))
    q = np.array([0.,.03,0.,.02,.005])
    original = w.pose(q)
    ball = w.ball.copy()
    mount = w.mount.copy()
    fixture(w,key)
    position,normal = w.pose(q)
    np.testing.assert_array_equal(position,original[0])
    np.testing.assert_array_equal(w.ball,ball)
    np.testing.assert_array_equal(w.normal,w.pose(w.home)[1])
    if key=="prior":
        np.testing.assert_array_equal(normal,original[1])
    if key in ("level","flat"):
        np.testing.assert_array_equal(w.normal,[0.,0.,1.])
    if key in ("fixed","flat"):
        np.testing.assert_array_equal(normal,w.normal)
    if key in ("relative","opposite"):
        sign = 1 if key=="relative" else -1
        np.testing.assert_allclose(w.mount-mount,[sign*np.deg2rad(1.5),0.])
