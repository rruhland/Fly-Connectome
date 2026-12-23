from types import SimpleNamespace

import numpy as np
import pytest

from scripts.continual.bounce_steering import Center, Probe, Regularized, Steering, Turn, response


def scenario():
    def pose(q):
        return np.array([[0.,0.,0.,q[0],q[1],1.]])
    player = SimpleNamespace(tick=11,axis=np.array([.6,0.,.8]),arm=SimpleNamespace(pose=pose))
    def update(packet):
        player.cue = np.array([packet[2]])
    player.update = update
    steering = Steering(player,Probe(33))
    steering.before(0.,np.zeros(5))
    return player,steering


def assign(player):
    player.update((18,np.array([.03,.01]),np.array([.03,.04,-1.7])))


def move(steering,*,change=True,broken=None):
    ref = np.zeros(5)
    for i in range(5):
        target = ref.copy()
        if change:
            target[0] -= .003
        row = dict(sampled=i/30,ack=i/30+.002,ref=ref.copy(),issued=target,
                   q=.8*ref,late=False)
        if i==2:
            if broken=="ref":
                row["ref"][1] -= .01
            if broken=="late":
                row["late"] = True
        steering.commit(row)
        ref = target


def cross(steering):
    steering.capture(.25,np.array([.03,.02,.15]))
    steering.capture(.30,np.array([.04,.02,.11]))
    steering.capture(.35,np.array([.05,.02,.042]))


def test_revised_approach_uses_one_draw_and_preserves_axial_drive():
    p,s = scenario()
    assign(p)
    expected = p.cue.copy()
    assert len(s.pending)==len(s.turns)==1
    assert s.current.contact==pytest.approx(.1)
    assert np.linalg.norm(s.current.cue)==pytest.approx(.04)
    assert (expected[0]-[.03,.04,-1.7])@p.axis==pytest.approx(0.)
    p.tick += 2
    s.before(1/30,np.zeros(5))
    assign(p)
    np.testing.assert_array_equal(p.cue,expected)
    assert len(s.turns)==1
    p.tick += 20
    s.before(11/30,np.zeros(5))
    p.update((40,np.zeros(2),np.array([0.,0.,-1.5])))
    assert len(s.turns)==2


@pytest.mark.parametrize("problem",["ref","late","no change","no feedback","missing view"])
def test_no_credit_without_intact_acknowledgements_feedback_and_return(problem):
    p,s = scenario()
    assign(p)
    if problem!="no feedback":
        move(s,change=problem!="no change",broken=problem)
    if problem=="missing view":
        s.capture(.22,None)
    cross(s)
    assert not s.records


def test_only_one_label_from_actual_issued_and_measured_normals():
    p,s = scenario()
    assign(p)
    move(s)
    assert not s.records
    cross(s)
    cross(s)
    row, = s.records
    assert row["issued"]==pytest.approx(2/30+.002)
    assert row["crossing"]==pytest.approx(.325)
    np.testing.assert_allclose(row["y"],[[-.9,0.],[-.72,0.],[.75,.5]])
    assert not s.pending


def test_response_reconstruction_and_direction_controls():
    examples = []
    for angle in np.linspace(0,2*np.pi,20,endpoint=False):
        z = np.array([np.cos(angle),np.sin(angle)])
        examples.append(dict(x=np.zeros((5,2)),z=z,y=np.stack((-z,-z,-.5*z)),
                             start=0.,issued=.09,contact=.10,crossing=.40))
    fit = Center(examples)
    np.testing.assert_allclose(fit.fit(),response(examples))
    point = Turn(0.,.1,np.array([.01,0.]),np.zeros(2),np.zeros(2),np.zeros(2))
    assert not fit.choose(point).any()
    point.offset[0] = .08
    np.testing.assert_allclose(fit.choose(point),[.04,0.])
    np.testing.assert_allclose(Center(examples,"reverse").choose(point),[-.04,0.])
    fixed = Center(examples,"fixed")
    fixed.learn(examples[0])
    assert fixed.count==len(examples)
    fit.learn(examples[0])
    assert fit.count==len(examples)+1
    fit.rhs[-1,0] *= -1
    assert not fit.choose(point).any()
    with pytest.raises(ValueError):
        fit.learn(dict(examples[0],issued=.15))


def test_regularized_feedback_is_continuous_and_bounded():
    fit = Regularized([])
    d = np.array([.012,-.016])
    np.testing.assert_allclose(fit.adjust(d,-.5),.04*.4*d/.02)
    np.testing.assert_array_equal(fit.adjust(d*0.,-.5),np.zeros(2))
    np.testing.assert_allclose(fit.adjust(d*20,-.5),.04*d/.02)
    np.testing.assert_allclose(fit.adjust(d,.5),-fit.adjust(d,-.5))
    assert np.linalg.norm(fit.adjust(d*1.e-5,-.5))<1.e-6


def test_online_fit_matches_saved_randomized_response():
    import json
    from scripts.bouncing.center_score import ROOT, examples
    fit = Center(examples())
    archived = json.loads((ROOT/"response.json").read_bytes())
    assert fit.count==archived["pairs"]==146
    np.testing.assert_allclose(fit.fit(),archived["fit"],atol=1.e-12,rtol=0)


def test_replay_uses_zero_intervention_and_only_learns_after_the_return():
    from scripts.bouncing.steering_report import Forecast
    p,_ = scenario()
    observer = Forecast([])
    p.update = lambda packet: setattr(p,"cue",np.array([packet[2]]))
    s = Steering(p,observer)
    s.before(0.,np.zeros(5))
    assign(p)
    np.testing.assert_array_equal(p.cue,[[.03,.04,-1.7]])
    move(s)
    assert observer.summary()==dict(turns=1,matched=0)
    cross(s)
    result = observer.summary()
    assert observer.online.count==1 and observer.fixed.count==0
    assert result["online"]==result["fixed"]==result["location"]
    assert result["matched"]==1
    assert result["median_predicted_lead_ms"]==100.
