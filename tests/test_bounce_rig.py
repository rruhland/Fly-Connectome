import numpy as np
import pytest

from scripts.continual.bounce_rig import Rig, Survey
from scripts.continual.bounce_survey import Lens
from scripts.continual.bounce_wrist import attach
from scripts.bouncing.live_rig import LiveRig
from scripts.continual.bounce_mount import projection


class Body:
    sign = (1,1)

    def pose(self, q):
        return np.array([[q[0],q[1],q[2],0.,0.,1.]])


def lens(origin):
    return Lens(np.array([319.5,239.5]), np.eye(3), np.array(origin), 415.)


def image(camera, point):
    relative = camera.rotation @ (point-camera.origin)
    z = relative[2]
    beta = .020**2/(z*z-.020**2)
    uv = relative[:2]/z*(1+beta)
    area = beta*np.sqrt(1+uv@uv/(1+beta))
    return np.r_[camera.center+camera.focal*uv, camera.focal*np.sqrt(area)]


def test_recover_public_pairs():
    body, rng = Body(), np.random.default_rng(5)
    true = Rig(lens([.15,-.06,-.65]),lens([-.05,-.09,-.35]))
    data = Survey((480,640,3))
    positions = []
    for i in range(55):
        q = rng.uniform(-.1,.1,5)
        ball = q[:3]+rng.uniform([-.05,-.05,.05],[.05,.05,.25])
        a = image(true.fixed,ball)
        b = image(attach(true.wrist,body,q),ball)
        if i < 45:
            data.observe(q,true.fixed.project(q[:3]+[0,0,.006]),a,b)
        else:
            positions.append((q,a,b,ball))
    fitted = data.refine(body,data.fit(body))
    for q,a,b,p in positions:
        assert np.linalg.norm(fitted.locate(body,q,a,b)-p) < .001
        assert fitted.locate(body,q,None,None) is None


def test_missing_unpaired_and_degenerate_data():
    data = Survey((480,640,3))
    q = np.zeros(5)
    data.observe(q,None,[3.,3.,1.],None)
    assert not data.pairs
    with pytest.raises(ValueError):
        data.fit(Body())
    for bad in ([0,0,0],[1,2,np.nan],[641,450,8]):
        with pytest.raises(ValueError):
            data.observe(q,None,bad,bad)
    for _ in range(12):
        data.observe(q,[320,240],[320,240,9],[315,240,11])
    with pytest.raises(ValueError,match="independent"):
        data.fit(Body())


def test_survey_from_bracketed_hardware_clock():
    rng = np.random.default_rng(9)
    true = Rig(lens([.15,-.06,-.65]),lens([-.05,-.09,-.35]))
    live = LiveRig(Body(),1.)
    key = ("auto",False)
    with pytest.raises(ValueError,match="16"):
        live.solve()
    for i in range(64):
        t = 2 + i*.2
        q = rng.uniform(-.1,.1,5)
        ball = q[:3]+rng.uniform([-.05,-.05,.05],[.05,.05,.25])
        live.observe(t-.02, q-.001)
        live.observe(t+.02, q+.001)
        live.observe(t+.02, q+.1)  # repeated feedback is ignored
        assert live.position(t) == pytest.approx(q)
        assert live.position(t-.08) is None
        mark = true.fixed.project(q[:3]+[0,0,.006])
        pair = np.array([image(true.fixed,ball), image(attach(true.wrist,Body(),q),ball)])
        j = projection(true.fixed,Body(),q)
        n = np.array([-.5,0.,np.sqrt(.75)])
        face = j @ ((np.eye(3)-np.outer(n,n))*.076**2) @ j.T
        live.add(t,key,mark,pair,face)
    live.solve()
    assert live.status()["ready"] and live.status()["blade_px"] < 1
    assert live.roll == pytest.approx(30.,abs=.5)
    p, measured, delta = live.locate(t, mark, pair)
    assert measured == pytest.approx(q)
    assert np.linalg.norm(p-ball) < .001
    assert delta == pytest.approx(p-q[:3]-[0.,0.,.026])
    with pytest.raises(ValueError,match="synchronized"):
        live.locate(t+10,mark,pair)
    with pytest.raises(ValueError,match="Blade changed"):
        for _ in range(3):
            live.locate(t,mark+55,pair)
    assert live.moved and not live.status()["ready"]


def test_stationary_duplicates_and_camera_changes():
    live = LiveRig(Body(),0.)
    for i in range(40):
        live.observe(i/30, np.zeros(5))
        live.add(i/30-.01, ("auto",False), [10,20], np.array([[13,14,5],[15,16,5]]))
    assert live.status()["blades"] == live.status()["pairs"] == 1
    live.add(1.4, ("auto",True), None, None)
    assert live.status()["moved"]
