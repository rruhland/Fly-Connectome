"""Public data isolation, smooth actuation and all-attempt accounting."""
from copy import deepcopy
import numpy as np

from scripts.continual import rally_contact94 as model, rally_contact94_live as static
from scripts.continual import rally_contact94_effect as actuator, rally_contact94_teacher as teacher
from scripts.continual import rally_contact94_trial as trial, rally_contact94_score as score


def example():
    body=trial.archive.ingredients(set())
    _,signals,_,u,_=next(trial.streams("earlier",set()))
    return body,signals,u


def test_current_frame_and_clock_do_not_depend_on_the_rest_of_the_observations():
    body,p,_=example()
    prior=model.views(body,**p)
    answer=prior["closure"]
    assert answer["h"]<=9.
    n=answer["k"]+1
    copy=dict(p,x=p["x"][:n],q=p["q"][:n],ref=p["ref"][:n])
    after=model.views(body,**copy)["closure"]
    np.testing.assert_array_equal(model.key(body,answer)[0],model.key(body,after)[0])
    assert model.label(body,copy["x"],copy["q"]) is None


def test_measured_label_comes_from_the_public_window():
    body,p,_=example()
    observed=model.label(body,p["x"],p["q"])
    assert observed["error"].shape==(2,)
    assert 0<observed["contact"]<len(p["q"])
    assert model.label(body,[None]*len(p["q"]),p["q"]) is None
    np.testing.assert_allclose(observed["frame"]@observed["frame"].T,np.eye(3),atol=1.e-9)
    assert np.isfinite(static.effect(body,observed)).all()


def test_angular_reflection_and_outward_side_leave_face_basis_invariant():
    a=np.array([.1,-1.4,1.,.36,-.48,.80])
    b=a.copy()
    b[3:]*=-1
    np.testing.assert_allclose(model.triad(a),model.triad(b))
    assert np.all(model.triad(a)[[0,1,2],[0,2,1]]>0.)


def test_teaching_and_player_profiles_agree_and_end_at_zero_displacement():
    z=np.linspace(-.04,.07,10)
    u=actuator.pulse(z)
    np.testing.assert_allclose(u,teacher.pulse.offsets(z))
    np.testing.assert_allclose(u.sum(0),0.,atol=1.e-12)
    assert not np.any(u[-1])
    assert np.max(abs(u))<.04
    zero=actuator.drive(np.array([0.,.05]),np.ones(3),np.ones((10,5)),.65)
    assert not np.any(zero)


def test_no_read_of_later_evidence_after_commitment():
    body,p,u=example()
    k=model.views(body,**p)["closure"]["k"]
    query=model.key(body,model.views(body,**p)["closure"])[0]
    bank=model.Map()
    bank.add(query,np.r_[.09,.01,np.full(10,.5)])
    limits=np.array([[.08]*5,[-2.]*5,[2.]*5])
    a=static.Stroke(body,bank,limits,p["f"],.012)
    out=[]
    for i,action in enumerate(u):
        if i<=k:
            out.append(a.step(p["x"][i],p["q"][i],p["ref"][i],action))
        else:
            out.append(a.step(None,None,None,action))
    np.testing.assert_array_equal(out[:k],u[:k])
    assert a.info["active"] and a.info["at"]==k and len(a.q)==k+1
    assert np.any(np.array(out[k:])!=u[k:]) and np.max(np.abs(out))<=.8


def test_memory_increments_only_when_crossing_is_observed():
    body,p,_=example()
    bank=model.Map()
    empty=deepcopy(p)
    empty["x"]=[None]*len(p["x"])
    assert not static.learn(bank,body,empty) and len(bank.keys)==0
    assert static.learn(bank,body,p) and len(bank.keys)==1
    hold=deepcopy(bank)
    assert static.learn(bank,body,p) and len(bank.keys)==2
    assert len(hold.keys)==1


def test_development_counts_missed_and_inactive_attempts():
    rows=trial.history.read(trial.DEVELOP)["rows"]
    assert len(rows)==227
    report=score.group(rows,"small")
    assert report["wins"]==203 and report["used"]==45
    assert len(report["shift"]["gained"])==len(report["shift"]["displaced"])==1
    assert not report["overlap"]


def test_probe_training_restricted_to_earlier_history():
    bank=actuator.load(set())
    assert len(bank.keys)==198
    evidence=trial.history.read(teacher.pulse.PULSES)
    assert all(r["index"][0]=="earlier" for r in evidence["rows"])
    assert evidence["checks"]==198*21


def test_pulse_effect_points_back_toward_zero_for_each_perturbation():
    from scripts.continual import rally_contact94_sign as sign
    rng = np.random.default_rng(2094)
    jac = rng.normal(size=(10,5))
    w,diag=sign.corrected(jac)
    assert np.all(diag<0.)
    assert np.all(diag>=-1.)
    for direction in np.eye(5):
        error=(direction+jac.T@(w@direction))/teacher.WIDTH
        assert np.linalg.norm(error)<np.linalg.norm(direction/teacher.WIDTH)


def test_stored_teacher_reverses_position_and_velocity_residual_together():
    from scripts.continual import rally_contact94_sign as sign
    with np.load(sign.MOTOR) as new,np.load(teacher.SKILL) as old:
        np.testing.assert_array_equal(new["keys"],old["keys"])
        np.testing.assert_array_equal(new["values"][:,:3],old["values"][:,:3])
        np.testing.assert_allclose(new["values"][:,3:],-old["values"][:,3:],rtol=0.,atol=1.e-12)


def test_unique_offers_transfer_same_coverage_and_no_diagnostic_leak():
    from scripts.continual import rally_contact94_sign as sign, rally_contact94_transfer as transfer
    first=trial.history.read(transfer.TEST)
    second=trial.history.read(sign.TEST)
    assert len(first["rows"])==len(second["rows"])==346
    assert first["training"]==second["training"]==["earlier","next"]
    assert not any("cl2077_" in p for d in (first,second) for p in d["pins"])
    for a,b in zip(first["rows"],second["rows"],strict=True):
        assert a["index"]==b["index"]
        assert a["before"]==b["before"] and a["written"]==b["written"]
        assert a["results"]["archive"]==b["results"]["archive"]
        assert a["issued"]["carry"]["at"]==b["issued"]["carry"]["at"] if a["issued"]["carry"] else b["issued"]["carry"] is None


def test_transfer_writes_start_at_the_same_prior_in_each_panel():
    from scripts.continual import rally_contact94_transfer as transfer
    data=trial.history.read(transfer.TEST)
    for panel,count in (("reuse",157),("later",189)):
        rows=[r for r in data["rows"] if r["index"][0]==panel]
        assert len(rows)==count
        n=402
        for r in rows:
            assert r["before"]==n
            n+=int(r["written"])
        assert any(r["written"] and not r["won"] for r in rows)
        assert any(r["written"] and r["won"] for r in rows)
