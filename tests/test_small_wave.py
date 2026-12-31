"""CL2011. Public correction, matched interventions, recovery and scoring."""
import ast
from hashlib import sha256
import inspect
import json

import numpy as np
import pytest

from scripts.continual import small_wave as motor
from scripts.continual import small_wave_diagnose as diag
from scripts.continual import small_wave_practice as practice
from scripts.continual import small_wave_panel as panel
from scripts.continual import small_wave_report as report
from scripts.continual.small_wave_diagnose import ROOT, last, load


def test_public_imports_and_validation():
    tree = ast.parse(inspect.getsource(motor))
    assert {n.name for s in ast.walk(tree) if isinstance(s,(ast.ImportFrom,ast.Import))
            for n in s.names}=={"numpy","edge_return","edge_return_session"}
    with pytest.raises(ValueError):
        motor.Frame(3,np.zeros(29),np.zeros((3,4)))
    with pytest.raises(ValueError):
        motor.Frame(2,motor.initial(),np.zeros((1,4)))
    with pytest.raises(ValueError):
        motor.Frame(1,motor.initial(),np.full((1,4),np.nan))


def test_response_and_approach():
    state = np.array([[.61,0.,-.4,1.],[.61,0.,-.4,0.],[.71,0.,-.4,1.],[.61,0.,.75,1.]])
    np.testing.assert_array_equal(motor.strength(state),[1.,0.,0.,0.])
    pose = np.zeros((4,3))
    active = np.ones(4)
    def evaluate(speed):
        return motor.correction(motor.initial(),state,pose,pose,pose,pose,.1*active,speed*active,pose)
    np.testing.assert_array_equal(evaluate(1.),pose)
    np.testing.assert_array_equal(evaluate(-1.),[[-2.,0.,0.],*[list(row) for row in pose[1:]]])


def test_no_change_for_uninformed_and_limited_when_conditioned():
    rng = np.random.default_rng(25)
    n = 16
    x,y = motor.previous.Frame(n,"follow"), motor.Frame(n,rng.normal(size=motor.DIM),np.zeros((n,4)))
    adjusted = motor.Frame(n,rng.normal(size=(n,motor.DIM)),np.tile([.59,0.,-.5,1.],(n,1)))
    w = rng.normal(size=(n,motor.previous.rates.DIM))*4.
    rate = v = q = p = np.zeros((n,3))
    for i in range(65):
        args = (q,rng.normal(size=q.shape),rng.uniform(.01,.21,n),
                rng.normal(size=n),rng.uniform(-29.,29.,q.shape),np.full(n,i<64))
        a,b = (f.rates(w,q,rate,*args) for f in (x,y))
        np.testing.assert_array_equal(a,b)
        np.testing.assert_allclose(x.center,y.center,rtol=0.,atol=1.e-12)
        u = adjusted.rates(w,p,v,*args)
        if i<64:
            assert abs(u-v).max()<=4
        else:
            assert not u.any()
        rate,v,q,p = a,u,q+a,p+u
        assert abs(p).max()<=34 and abs(u).max()<=8


def test_training_objective_charges_motion_and_fragility():
    scores = np.zeros((6,1,3,7))
    scores[:,:,:,0] = 1
    for i in range(3):
        scores[i+1,:,:,4+i] = 4
    scores[4,0,:,0] = [0,2,1]
    scores[5,0,:,0] = [2,2,2]
    q = practice.quality(scores)[:,0]
    assert q[5]>q[0] and np.all(q[0]>q[1:5])


def test_lock_and_interventions():
    actual = load(ROOT/"roster.json.gz")
    assert panel.pins()==panel.LOCK.read_text()
    assert last.earlier.encode(panel.rosters())==last.earlier.encode(actual)
    weak = actual["weak"]
    p = np.asarray(weak["params"]).reshape(24,3,5,192)
    assert (p[:,:,:,106]==np.array(diag.SIGNS)[None,:,None]).all()
    p[:,:,:,106] = 0
    assert (p==p[:,:1]).all()
    for k in ("shifted","camera","groups"):
        x = np.asarray(weak[k]).reshape(-1,3)
        assert (x==x[:,:1]).all()
    changed = np.asarray(actual["change"]["params"])
    assert (changed[:,3:6,109]!=changed[:,:3,109]).all()
    np.testing.assert_array_equal(changed[:,6:,109],changed[:,:3,109])
    np.testing.assert_array_equal(changed[:,6:,31:107],changed[:,:3,31:107])


def test_public_history_reproduces_prior_camera_and_acquired_responses():
    import cv2
    cv2.setNumThreads(1)
    trial = panel.trial
    sample = load(ROOT/"pilot.json.gz")
    spec = sample["roster"]
    p = np.asarray(spec["params"][0])
    scene = spec["camera"][0]
    with np.load(practice.FIT) as data:
        modes = dict(prior=None,initial=motor.initial(),learned=data["gains"])
    obs,_ = trial.history(p,scene,spec["shifted"][0],modes)
    obs = json.loads(last.earlier.encode(obs))
    for k,v in obs.items():
        assert v==sample["games"][k][0]
    actor = trial.live.prior.player("curve")
    for j, row in enumerate(obs["prior"]):
        empty = trial.live.render.empty(p[j],scene+j,scene,spec["shifted"][0])
        ref = trial.live.trial(actor.weights(),practice.steering(),actor.estimate().values(),
                               "all",empty,0.,p[j],scene+j,scene,spec["shifted"][0],"paired")
        for k in ("command","hits","power","strict","measured","issued"):
            assert ref[k]==row[k]
        assert json.loads(last.earlier.encode(ref["supported"]))==row["reading"]
        actor = trial.live.prior.advance(actor,{"reading":ref["supported"]})


def test_minimum_is_across_matching_offers_and_not_total_per_sign():
    a = np.array([[2,2,0],[2,0,2],[2,1,1],[3,2,1],[3,1,1],[3,2,3]])
    b = np.zeros_like(a)
    q = report.worst({k:dict(power=x,strict=x) for k,x in (("initial",a),("prior",b))})
    assert q["scores"]["initial"]["power"]["total"]==2
    assert q["differences"]["prior"]["power"]["omit_best"]==0


@pytest.mark.parametrize("name", panel.MODES)
def test_locked_reports(name):
    archive = load(ROOT/f"{name}.json.gz")
    assert archive["lock"]==sha256(panel.LOCK.read_bytes()).hexdigest()
    s = load(ROOT/"report.json.gz")["panels"][name]
    rows = archive["games"]
    for k,sessions in rows.items():
        recorded = s["groups"]["all"]["after"]["scores"][k]
        later = [r for g in sessions for r in g[1:]]
        assert sum(r["power"] for r in later)==recorded["powers"]
        assert sum(r["strict"] for r in later)==recorded["total50"]
        assert sum(r["active"] for r in later)==recorded["armed"]
        for j,g in enumerate(sessions):
            assert g[0]==rows["prior"][j][0] or k=="frozen"
            assert g[0]["command"]==rows["prior"][j][0]["command"]
            assert g[0]["before"]["count"]==0
            assert all(r["after"]==following["before"] for r,following in zip(g,g[1:]))
            if k in ("frozen","once"):
                assert g[-1]["after"]["count"]<=int(k=="once")
            for row in g:
                u = np.array(row["command"])
                d = np.diff(u,axis=0,prepend=0)
                assert abs(u).max()<=34 and abs(d).max()<=8
                assert not d[row["end"]:].any() and not d[:row["start"]].any()
                assert not u[:,[0,4]].any()
