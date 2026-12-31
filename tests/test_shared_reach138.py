"""CL2138 causal inputs, optical memory, direct commands and paired evidence."""
from copy import deepcopy
from functools import lru_cache
import gzip
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

from scripts.continual import shared_reach138_live as app,shared_reach138_feedback as delayed
from scripts.continual import shared_reach138_transfer as study
from scripts.continual.shared_reach138_cases import ROOT,prior


@lru_cache(maxsize=3)
def saved(name):
    path = ROOT/name
    return json.loads(gzip.decompress(path.read_bytes()) if name.endswith(".gz") else path.read_bytes())


@pytest.fixture(scope="module")
def skill():
    return app.load(set())


@pytest.fixture(scope="module")
def prior_skill():
    return prior.live.load(set())


def test_packaged_arrays_have_no_episode_addresses():
    files = set()
    app.load(files)
    assert {f for f in files if f.suffix!=".py"}=={app.WEIGHTS}
    with np.load(app.WEIGHTS,allow_pickle=False) as d:
        assert set(d.files)=={"center","scale","X","gram","mean","keys","pose","score","advantage",
                              "x0","x1","z0","z1","c0","c1"}
        for key in d.files:
            assert d[key].dtype==np.float64 and np.isfinite(d[key]).all()


def test_two_read_delay_and_missing_image(skill):
    x = [.07,-.65,1.44,.55,3.18,-.44]
    rim = [315.,108.,-.13,43.,8.,.26,520.]
    expected = skill.early.predict([x]*5,[rim,None,rim])
    np.testing.assert_array_equal(expected,skill.early.predict([x]*5+[None],[rim,None,rim,[],[]]))
    assert skill.early.predict([x]*5,[None,None,None,rim,rim]) is None
    assert skill.early.predict([x]*4,[rim]*5) is None
    assert skill.early.predict([x]*4+[None],[rim]*5) is None


def test_prior_reflects_ball_and_visible_blade(skill):
    x = [.04,-.70,1.58,.52,3.06,-.42]
    rim = [312.,83.,.10,42.,15.,.21,710.]
    y = skill.early.predict([x]*5,[rim,None,rim])
    x = app.base.AIM*x
    rim[0],rim[2] = 640.-rim[0],-rim[2]
    other = skill.early.predict([x]*5,[rim,None,rim])
    np.testing.assert_allclose(y*app.base.AIM,other,rtol=0.,atol=1.e-9)


def test_acceleration_bound_and_posture(skill):
    limits = np.array(saved("prepare.json.gz")["limits"])
    f = np.array([.26,.98,.41,.12,-3.31,.14])
    q = np.array([.12,-.85,-1.12,.95,-.77])
    last = np.zeros(5)
    actor = app.base.Ready(skill.prepare,f,limits,q,last)
    for _ in range(95):
        u = actor.issue(q)
        assert np.max(abs(u))<=.8
        assert np.max(abs((u-last)*limits[0]))<=.011000001
        q = np.clip(q+limits[0]*u,*limits[1:])
        last = u
    np.testing.assert_allclose(q,actor.goal,rtol=0.,atol=1.e-7)


def test_motion_does_not_consult_late_ball(skill,prior_skill):
    d = saved("first-pilot.json.gz")["rows"][0]
    x = next(r for r in saved("precuts.json.gz")["rows"] if r["key"]==d["key"])
    p = x["public"]
    limits = np.array(saved("prepare.json.gz")["limits"])
    ready,_,_,ref = study.audit.test.approach((skill.early,skill.prepare),x,limits)
    body = np.array(d["cut"]["q"][:5])
    actor = app.base.Stroke(skill.banks,prior_skill,ready,p["f"],body,support=False)
    for i in range(46):
        u = actor.step(p["post"][i] if i<5 else object(),body,ref)
        if i<4:
            np.testing.assert_allclose(u,d["prefix"][i],rtol=0.,atol=1.e-9)
        assert abs(u).max()<=.8
        ref = np.clip(ref+limits[0]*u,*limits[1:])
    np.testing.assert_allclose(actor.code,d["options"]["policy"]["code"],rtol=0.,atol=1.e-9)
    np.testing.assert_array_equal(actor.step(None,body,ref),np.zeros(5))


def test_learning_waits_for_observed_ascent(prior_skill):
    a = SimpleNamespace(retarget=SimpleNamespace(map=app.online.vision.transit.Readout()))
    b = deepcopy(a)
    app.seed(a,prior_skill)
    app.seed(b,prior_skill)
    with pytest.raises(ValueError):
        app.seed(a,prior_skill)
    for r in saved("precuts.json.gz")["rows"][:40]:
        packet = r["public"]
        eye = app.online.Learning(packet["f"])
        for k,x in enumerate(packet["post"]):
            entry = eye.read(x)
            if entry is None:
                continue
            assert k>=eye.up+2 and k>4 and -1.245<x[1]<=-1.16
            assert eye.read(x) is None
            assert a.retarget.map.learn(*entry)
            assert a.retarget.map.n==184 and b.retarget.map.n==183
            np.testing.assert_array_equal(b.retarget.map.w,prior_skill.eye.w)
            assert not np.array_equal(a.retarget.map.w,b.retarget.map.w)
            return
    pytest.fail("no valid public update in the fixture")


def test_delayed_change_preserves_issued_prefix():
    correction = np.linspace(-.018,.02,11)
    v = delayed.perturb(correction,20.,10,42)
    np.testing.assert_array_equal(v[:11],np.zeros((11,5)))
    tape = np.zeros((42,5))
    limits = np.array(saved("prepare.json.gz")["limits"])
    ready = np.array([.21,1.12,.4,.3,-3.,.5])
    command = delayed.correct(tape,correction,ready,np.zeros(11),10,.035,limits)
    np.testing.assert_array_equal(command[:10],tape[:10])
    assert .0<np.max(abs(command))<=.8
    assert delayed.correct(tape,correction,ready,np.zeros(11),18,.03,limits) is tape


def test_native_and_controller_forecasts_match():
    data = saved("adapter.json")["rows"]
    assert len(data)==48
    for choice in (False,True):
        pool = [s for s in data if s["writes"]==choice]
        assert sum(t["cues"] for t in pool)==286
        assert max(t["error"] for t in pool)<1.e-7
        assert pool[-1]["memory"]["updates"]==(393 if choice else 183)


def test_combined_development_and_motion():
    data = saved("development-summary.json")
    measured = data["all"]
    assert measured["counts"]==dict(n=660,old=[594,560,630],point=[620,588,642])
    old,new = [measured["motion"][k] for k in ("old","point")]
    assert new["geometry"]["negative"]==0 and new["geometry"]["samples"]>500000
    assert np.all(np.array(old["measured"]["axis_jerk"])>new["measured"]["axis_jerk"])
    assert old["measured"]["rapid_per_second"]<new["measured"]["rapid_per_second"]
    assert measured["pair"]["point"]["minus_best"]==[25,25]
    assert data["unused_late"]==1
    assert data["memory"]["response"]["n"]==210


def test_transition_precedes_transfer_and_remains_fixed():
    lock = study.read(study.LOCK,set())
    assert lock["initial"]==183 and len(lock["excluded"])==1438
    assert all(v[0].startswith(("cl2100","cl2109")) for v in lock["panels"])
    for path in (app.WEIGHTS,Path(study.__file__).relative_to(Path.cwd()),study.PLAN):
        assert str(path) in lock["pins"]


def test_complete_transfer_accounting():
    data = saved("results.json")
    arms = ("old","frozen","carry")
    total = data["counts"]
    assert sum(d["all"]["n"] for d in data["streams"].values())==1451
    assert sum(d["unique"]["n"] for d in data["streams"].values())==total["n"]
    for arm in arms:
        landed,stable,contact = total[arm]
        assert 0<=stable<=landed<=contact<=total["n"]
        np.testing.assert_array_equal(total[arm],np.sum([s["counts"][arm] for s in data["panels"].values()],axis=0))
    np.testing.assert_array_equal(data["memory"]["net"],np.subtract(total["carry"],total["frozen"]))
    assert len(data["panels"])==2 and len(data["streams"])==4
    for mode in arms[1:]:
        values = data["motion"][mode]
        assert values["geometry"]["samples"]>100000
        np.testing.assert_array_equal(data["pair"][mode]["net"],np.subtract(total[mode],total["old"]))
