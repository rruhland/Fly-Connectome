import numpy as np

from scripts.continual import rim_authority as actor, rim_authority_score as score


def sample(y=.04,vy=.10,count=1,h=0.):
    return dict(choice=dict(ratio=.8,originalH=h),obs=dict(now=.1,shaft=dict(y=y,vy=vy)),
                effect=dict(n=count,ratio=.8,request=dict(incoming=-1.6,time=.65)))


def test_direction_and_missing():
    assert actor.direction(None)==actor.direction(.059999)==0
    assert actor.direction(-.060)==-1
    assert actor.direction(.060)==1
    assert actor.offset(None,.5) is None
    assert actor.offset(sample()["obs"]["shaft"],.5,True)==.04


def test_entry_independent_of_future_revisions():
    a = sample()
    early,p = actor.probes([a],0,[(0.,9.,1.)])
    later,q = actor.probes([a,sample(-.15,0.,2,-1.)],0,[(0.,9.,1.),(.5,9.,.8)])
    assert early["reach"]==later["reach"]
    assert "position" not in early and "late" not in early
    np.testing.assert_array_equal(p,q[:,:1])
    assert later["late"]==(1,-.15)


def test_no_entry_cannot_disable_earlier_angle():
    t = [sample(),sample(h=-.5)]
    a,x = actor.probes(t,None,None)
    b,y = actor.probes(t,1,[(.1,8.,1.)])
    i = actor.ROLES.index("angle")
    assert a["angle"]==b["angle"]
    np.testing.assert_array_equal(x[i],y[i])
    np.testing.assert_array_equal(x[i,0],actor.ANGLE)
    assert not x[i,1].any() and "reach" not in a


def test_mirror_and_fade():
    s = sample(.09,0.)
    _,v = actor.probes([s]*3,0,[(t,9.,1.) for t in (0.,.5,1.)])
    a,b = v[1:3]
    np.testing.assert_array_equal(a,-b)
    np.testing.assert_allclose(a,[[3,-2,-1],[1.5,-1,-.5],[0,0,0]])
    assert not a.sum(axis=1).any()


def test_cached_identity_and_warnings():
    d = score.pair.read(score.RESULT)
    bank = score.pair.read(score.BANK)
    assert len(bank["records"])==len(d["rows"])==120
    for a,b in zip(bank["records"],d["rows"],strict=True):
        assert a["seed"]==b["seed"] and b["base"]["first"] is None
        for name in ("late","reach","angle","position"):
            if b[name]["first"] is not None:
                assert b["warning"][name][0]<=b[name]["first"]


def test_exact_public_pair_gains():
    d = score.pair.read(score.RESULT)
    wins = [r["seed"] for r in d["rows"] if r["base"]["n"]<2<=r["reach"]["n"]]
    assert wins==[181319,181320,187219]
    s = d["stats"]["all"]
    assert (s["base"]["n"],s["reach"]["n"],s["late"]["n"])==(203,207,203)
    assert s["reach"]["losses"]==0
    assert s["reach"]["motion"]["measured"]["rapid"]>s["base"]["motion"]["measured"]["rapid"]
