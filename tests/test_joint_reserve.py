"""CL2020. Public controller, learned credit, paired histories and held reissue."""
import ast
from hashlib import sha256
import inspect
import json

import numpy as np
import pytest

from scripts.continual import joint_reserve as motor
from scripts.continual import joint_reserve_analysis as analysis
from scripts.continual import joint_reserve_association as public
from scripts.continual import joint_reserve_credit as practice
from scripts.continual import joint_reserve_learn as learn
from scripts.continual import joint_reserve_panel as panel
from scripts.continual import joint_reserve_report as report
from scripts.continual import joint_reserve_rounding as numerical
from scripts.continual.joint_reserve_fit import archive, ROOT, FIT

load = archive.load


def test_controller_public_imports():
    for module in (public,motor):
        tree = ast.parse(inspect.getsource(module))
        imports = {n.name for s in ast.walk(tree) if isinstance(s,(ast.Import,ast.ImportFrom))
                   for n in s.names}
        assert imports<={"numpy","edge_return","edge_return_session","strength","joint_reserve"}


def test_neighborhood_support_and_gate():
    center = np.arange(motor.K*6).reshape(motor.K,6)
    far = np.zeros(6)+9999.
    r = motor.local(np.stack([center[3],far]),center)
    assert r.shape==(2,motor.K) and r[0].argmax()==3 and r[0].sum()<1.
    assert r[0,3]>.8 and not r[1].any()
    q = np.array([[.60,0.,-.75,1.],[.60,0.,-.75,0.],[.75,0.,-.75,1.],
                  [.60,0.,1.2,1.],[.61,.12,-.7,1.]])
    np.testing.assert_array_equal(motor.amplitude(q),[1.,0.,0.,0.,0.])
    with pytest.raises(ValueError):
        motor.Frame(1,q[:1],center,np.full((motor.DIM,),np.nan))
    with pytest.raises(ValueError):
        motor.Frame(1,q[:1],center[:-1],np.zeros(motor.DIM))


def test_rounding_identity_and_rate_limits():
    rng = np.random.default_rng(54)
    n = 32
    cold = motor.edge_return.Frame(n,"follow")
    centers = rng.normal(size=(motor.K,6))
    weights = 4*rng.normal(size=(n,36))
    delta = rng.normal(size=(n,motor.DIM))*18.
    blind = numerical.CheckedFrame(n,np.zeros((n,4)),centers,delta)
    raw = motor.Frame(n,np.zeros((n,4)),centers,delta)
    first_tie = None
    active = motor.Frame(n,np.tile([.604,0.,-.7,1.],(n,1)),centers,delta)
    ref = rate = new_ref = new_rate = np.zeros((n,3))
    changed = 0
    for t in range(61):
        data = (rng.normal(size=(n,3))*6.,rng.normal(size=(n,3)),rng.uniform(.01,.2,n),
                rng.uniform(-1.8,1.5,n),rng.uniform(-29.,29.,(n,3)),np.full(n,t<60))
        a,b = [x.rates(weights,ref,rate,*data) for x in (cold,blind)]
        raw_step = raw.rates(weights,ref,rate,*data)
        if first_tie is None and np.any(raw_step!=a):
            first_tie = (t,abs(raw_step-a).max())
        correction = active.rates(weights,new_ref,new_rate,*data)
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(cold.center,blind.center,atol=1.e-11,rtol=0.)
        changed += np.sum(b!=correction)
        if t<60:
            assert abs(correction-new_rate).max()<=4
        else:
            assert not correction.any()
        ref,rate = ref+a,a
        new_ref,new_rate = new_ref+correction,correction
        assert abs(new_ref).max()<=34 and abs(correction).max()<=8
    assert changed>0
    assert first_tie==(33,1.)


def test_separate_feedback_and_permuted_credit():
    policy,wrong = learn.policy(),learn.policy(wrong=True)
    np.testing.assert_array_equal(policy.sites,wrong.sites)
    np.testing.assert_array_equal(policy.actions,wrong.actions)
    np.testing.assert_array_equal(np.roll(policy.credit,137,axis=0),wrong.credit)
    np.testing.assert_array_equal(policy.actions,practice.candidates())
    assert np.all(np.count_nonzero(policy.actions[1:],axis=1)==1)
    assert policy.choose(np.zeros(4),np.ones(5))==0
    assert policy.choose(np.array([.6,.01,-.6,.9]),None)==0
    assert public.anchor(None) is None
    assert learn.sparse()==7
    with pytest.raises(ValueError):
        public.Policy(policy.centers,policy.actions,policy.sites,policy.credit,0.)


def test_held_out_sites_do_not_predict_their_own_response():
    rng = np.random.default_rng(6)
    x,y = rng.normal(size=(32,8)),rng.normal(size=(32,5))
    old = public.response(x,x,y,1.,exclude_self=True)
    y[7] += 30.
    new = public.response(x,x,y,1.,exclude_self=True)
    np.testing.assert_array_equal(old[7],new[7])
    assert not np.allclose(old[2],new[2])


def test_rebuild_pilot_neighborhoods_and_exact_controls():
    with np.load(FIT) as data:
        np.testing.assert_allclose(practice.fit.vocabulary(),data["centers"],rtol=0.,atol=1.e-13)
    analysis.validate(load(ROOT/"association.json.gz"),load(ROOT/"pilot.json.gz"))


def test_roster_and_lock():
    assert panel.pins()==panel.LOCK.read_text()
    spec = load(ROOT/"roster.json.gz")
    encode = archive.last.earlier.encode
    assert encode(spec)==encode(panel.rosters())
    weak = np.asarray(spec["weak"]["params"]).reshape(36,3,5,192)
    assert (weak[:,:,:,106]==np.asarray(archive.SIGNS)[None,:,None]).all()
    weak[:,:,:,106] = 0.
    assert (weak==weak[:,:1]).all()
    for k in ("camera","shifted","groups"):
        y = np.asarray(spec["weak"][k]).reshape(-1,3)
        assert (y==y[:,:1]).all()
    swap = np.asarray(spec["change"]["params"])
    np.testing.assert_array_equal(swap[:,3:6,106],-swap[:,:3,106])
    np.testing.assert_array_equal(swap[:,6:,106],swap[:,:3,106])
    np.testing.assert_array_equal(swap[:8,3:6,109],swap[:8,:3,109])
    assert (swap[8:,3:6,109]!=swap[8:,:3,109]).all()
    np.testing.assert_array_equal(swap[:,6:,109],swap[:,:3,109])


def test_surface_clearance_is_relative_to_the_moving_face():
    c = archive.c
    lane = np.zeros((1,6,26))
    span = lane[0]
    span[:,c.LIVE] = 1.
    span[:,11] = 1.
    span[:,14] = [.026,.080,.026,.066,.076,.026]
    span[[0,2,5],c.CLOSING] = 1.
    np.testing.assert_allclose(report.separation(lane,1,1),[50.])
    span[3:5,8] = .02
    np.testing.assert_allclose(report.separation(lane,1,1),[30.])


def test_repeat_a_full_responsive_history():
    spec = load(ROOT/"roster.json.gz")["weak"]
    sample = load(ROOT/"weak.json.gz")["games"]
    i = next(j for j,g in enumerate(sample["initial"]) if any(r["choice"] for r in g))
    small = {k:[v[i]] for k,v in spec.items() if k!="seed"}
    check = panel.session.play(small,panel.MODES["weak"])
    rows = json.loads(archive.last.earlier.encode(check["games"]))
    for key in sample:
        assert rows[key][0]==sample[key][i]


@pytest.mark.parametrize("name",panel.MODES)
def test_chronological_history_and_all_denominators(name):
    log = load(ROOT/f"{name}.json.gz")
    assert log["lock"]==sha256(panel.LOCK.read_bytes()).hexdigest()
    results = load(ROOT/"report.json.gz")["panels"][name]
    totals = json.loads((ROOT/"summary.json").read_text())["panels"][name]
    for k,histories in log["games"].items():
        rows = [r for g in histories for r in g[1:]]
        summary = totals[k]
        assert summary["n"]==len(rows)
        assert summary["armed"]==sum(r["active"] for r in rows)
        assert summary["powers"]==sum(r["power"] for r in rows)
        assert summary["total50"]==sum(r["strict"] for r in rows)
        assert sum(summary["distribution"])==len(rows)
        if "moving_45_runs" in summary:
            assert np.all(np.array(summary["moving_45_runs"])<=summary["runs"])
        for i,g in enumerate(histories):
            assert g[0]["choice"]==0 and g[0]["before"]["count"]==0
            assert g[0]["command"]==log["games"]["prior"][i][0]["command"]
            assert all(x["after"]==y["before"] for x,y in zip(g,g[1:]))
            if k in ("once","frozen"):
                assert g[-1]["after"]["count"]<=int(k=="once")
            for r in g:
                panel.session.live.replay.verify(r)
        x = results["groups"]["all"]["after"]["scores"][k]
        assert x["powers"]==summary["powers"] and x["runs"]==summary["runs"]
        d = results["effects"][k]["effects"]["2"]
        assert d["gained"]-d["lost"]==totals["initial"]["runs"][1]-summary["runs"][1]


def test_clearance_of_every_displaced_weak_opening():
    import csv
    from scripts.continual import joint_reserve_gap as gap
    views = load(ROOT/"report.json.gz")["panels"]["weak"]["detail"]
    recorded = list(gap.matched(load(ROOT/"weak.json.gz")["games"],views))
    with (ROOT/"openings.csv").open() as stream:
        saved = list(csv.DictReader(stream))
    assert [{k:str(v) for k,v in row.items()} for row in recorded]==saved
    assert len(recorded)==11 and sum(x["result"]=="gain" for x in recorded)==10
    assert all(x["awarded_clearance_mm"]<45. for x in recorded)
    thresholds = json.loads((ROOT/"gap.json").read_text())["weak"]
    for k,values in thresholds.items():
        assert values["45"]["runs"]==views[k]["clearance"]["runs"]


def test_numerical_audit_preserves_fresh_graded_sequences():
    numbers = json.loads((ROOT/"rounding.json").read_text())
    summary = load(ROOT/"report.json.gz")["panels"]
    for name in panel.MODES:
        variants = summary[name]["detail"]["initial"]["choices"]
        assert sum(v for k,v in variants.items() if k!="0")==numbers[name]["nonzero"]
        assert all(v["before"]==v["after"] and v["strict_before"]==v["strict_after"]
                   for v in numbers[name]["changed"])
