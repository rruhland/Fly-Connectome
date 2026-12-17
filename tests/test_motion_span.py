import numpy as np
from scripts.continual import motion_span as motor
from scripts.continual.motion_span_score import assess,movement,evaluate


def test_projection_and_shuffle():
    rng = np.random.default_rng(412)
    q = rng.normal(size=(20,7))
    q[:,2] = .44
    y = rng.normal(size=(20,46,5))*.01
    modes = motor.basis(q,y)
    offset = (q@rng.normal(size=(7,230))).reshape(y.shape)
    np.testing.assert_allclose(motor.basis(q,y+offset),modes,atol=1e-12)
    np.testing.assert_allclose((modes**2).sum(1),(motor.shuffle(modes)**2).sum(1))
    u = motor.variations(modes,q[0],y[0],(q,y))
    assert u.shape==(26,46,5)
    np.testing.assert_allclose((u[2]+u[3])/2,y[0],atol=1e-12)


def test_only_precontact_rescues():
    q = np.zeros((3,18,5))
    q[1:,9,3] = .2
    def trial(t):
        return dict(hit=True,stable=True,side=1,tick=t)
    r = dict(id=3,leg=0,encoders=q,outcomes=[dict(hit=False,stable=False,side=0),trial(10.),trial(10.1)])
    np.testing.assert_allclose(movement(r),[0.,0.,.2])
    result = evaluate([r],['base','early','late'],{'union':[1,2]})
    assert not result['early']['large_rescues']
    assert result['late']['large_rescues']==result['union']['rescues']==[[3,0]]


def test_support_requires_real_displacement_and_both_halves():
    def arm(n,d):
        return dict(rescues=list(range(n)),large_rescues=list(range(d)),stable=n)
    def score(a,b,d):
        return assess(dict(all=dict(ordered=arm(a+b,d),shuffled=arm(4,0)),
                           A=dict(ordered=arm(a,0)),B=dict(ordered=arm(b,0))))
    assert score(2,4,2)['temporal']
    assert not score(1,5,2)['support']
    assert not score(3,3,1)['support']
