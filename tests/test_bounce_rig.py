import numpy as np
import pytest

from scripts.continual.bounce_rig import Rig, Survey
from scripts.continual.bounce_survey import Lens
from scripts.continual.bounce_wrist import attach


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
