import numpy as np
from scripts.experimental import tt693_recall_route as T


def history(x,r):
    return [dict(x=[x,-1.,.94,.7,-3.7,.3],q=[0.]*6,ref=[r*i]*6) for i in range(25)]


def test_retrieve_only_at_two_visual_cues():
    a,b = history(-.1,.012),history(.1,-.024)
    route = T.Route([a,b],None,(np.ones(6)*.1,))
    issue,ids = route.control("copy")
    ref = np.zeros(6)
    for i in range(10):
        x = a[14]["x"] if i==0 else b[14]["x"]
        v = issue(i,x,None,None,ref)
        np.testing.assert_allclose(v[:5],.12 if i<5 else -.24)
        assert v[5]==0.
    assert ids==[0,1]


def test_mix_retains_recipient_initial_body_and_uses_new_observation():
    a,b = history(-.1,.012),history(.1,-.024)
    h = T.mix(dict(history=a),dict(history=b),.18)
    assert h[14]["ref"]==b[14]["ref"]
    assert abs(h[14]["x"][3]-.88)<1.e-9
    assert a[14]["x"][3]==b[14]["x"][3]==.7


def test_ramp_respects_rate_limits_even_from_distant_posture():
    a = history(0.,.07)
    r = T.Route([a],None,(np.ones(6)*.1,))
    issue,_ = r.control("ramp")
    np.testing.assert_allclose(issue(0,a[14]["x"],None,None,np.zeros(6)),np.r_[np.full(5,.8),0.])
