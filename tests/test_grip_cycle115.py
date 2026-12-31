"""CL2115 mechanics, score, optical causality, and paired data checks."""
import gzip
import json

import numpy as np
import pytest

from scripts.continual import grip_cycle115 as lab
from scripts.continual import grip_cycle115_brake as recovery
from scripts.continual import grip_cycle115_response as loaded
from scripts.continual import grip_cycle115_score as score
from scripts.continual import grip_cycle115_marks as marks


def read(name):
    with gzip.open(lab.ROOT/name) as f:
        return json.load(f)


def independent(dense,minimum):
    r=dense.reshape(-1,26)
    ids=np.flatnonzero(r[:,23])
    n=0
    for i,j in zip(ids[1:], [*ids[2:],len(r)]):
        if r[i,21]<=.05:
            break
        ok=False
        for a in r[i:j]:
            if not a[19]:
                break
            if (a[14]-r[i,14]>=minimum and
                    np.dot(a[12:15]-a[6:9],a[9:12])-.026>=minimum):
                ok=True
                break
        if not ok:
            break
        n+=1
    return n


@pytest.mark.parametrize('kind',('desk_pitch','strong'))
def test_angular_impulse_on_stationary_support(kind):
    """Closed form for the first flight, before the next contact."""
    p,k,_,model=lab.source.source(0,160)
    u=np.zeros((16,5))
    a=lab.run(p[1],k,model,kind,u).reshape(-1,26)
    d=score.evaluate(p[1],k,model,kind,u,True).reshape(-1,26)
    hit,=np.flatnonzero(d[:,23]>0)
    np.testing.assert_array_equal(d[:hit+1],a[:hit+1])
    np.testing.assert_array_equal(d[:,12:18],a[:,12:18])
    r=d[hit]
    n=r[9:12]
    y=np.array([0.,1.,0.])-n*n[1]
    arm=(r[12:15]-r[6:9])@(y/np.linalg.norm(y))
    kick=-.0027/.200*(1+r[24])*r[23]*(1+arm/.220)
    w,b=((19.590118237217073,4.82564550784612) if kind=="desk_pitch"
         else (23.876104167282428,1.6754371534990524))
    t=d[hit:,0]-r[0]
    expected=kick*np.exp(-b*t)*np.sin(w*t)/w
    assert kick<-.03
    np.testing.assert_allclose(d[hit:,18],expected,atol=1e-12,rtol=0.)


def test_replay_long_loaded_tape_and_delay():
    rows=read("loaded-001.json.gz")
    assert len(rows["diagnostics"])==64
    r=rows["diagnostics"][0]
    p,k,_,model=lab.source.source(0,160)
    u=np.zeros((lab.HORIZON,5))
    u[:,1:4]=r["command"]
    lab.check(u,rows["groups"]["carry"][0]["start"])
    for field,delay in [("all",0.),("lag",.005)]:
        cfg=dict(model,delay=model["delay"]+delay)
        d=loaded.replay(p[0],k,cfg,(0,0,1),u)
        assert [independent(d,x) for x in (.045,.050)]==r[field]
        assert r[field][0]>=8
    assert r["brake"][0]>=8
    assert r["expiry"][0]<8


def test_every_teacher_limits_and_counts():
    start=lab.origins()
    for name in lab.TOOLS:
        rows=read(name+".json.gz")["rows"]
        assert len(rows)==len(start)==64
        for r,old in zip(rows,start):
            u=np.zeros((lab.HORIZON,5))
            u[:,1:4]=r["command"]
            lab.check(u,old["start"])
            assert r["score"][0]>=r["teacher"]>=0
    rows=read("replay.json.gz")["rows"]
    for key,records in rows.items():
        assert score.table(records)==json.loads((lab.ROOT/"summary.json").read_bytes())[
            "results"][key]["all"]
        assert all(r["all"][0]>=r["brake"][0] and r["all"][0]>=r["expiry"][0]
                   for r in records)


def test_early_failure_cannot_be_repaired_by_later_clearance():
    d=np.zeros((8,26))
    d[:,11]=d[:,19]=1
    d[[0,2,4],23]=1.
    d[2,21]=.05
    d[4,21]=.11
    d[[0,2,4],14]=.026
    d[[1,3,5],14]=.1
    assert lab.powers(d)==[0,0]
    d[2,21]=.10
    assert lab.powers(d)==[2,2]
    d[3,8]=.05
    assert lab.powers(d)==[0,0]


def test_action_braking_bounds():
    rng=np.random.default_rng(215)
    for state in (np.array([0,-34,32,0,0]),np.array([0,31,-34,34,0])):
        a=recovery.bounded(state,rng.normal(0,15,(31,10,3)))
        d=np.diff(np.concatenate([np.tile(state,(len(a),2,1)),a],axis=1),axis=1)
        assert abs(a).max()<=34 and abs(d).max()<=8 and abs(np.diff(d,axis=1)).max()<=4
        assert not d[:,12:].any()
    with pytest.raises(ValueError):
        recovery.bounded(state,np.zeros((2,11,3)))


def test_braking_reduces_whole_travel_with_fixed_power_prefix():
    runs=read("brake.json.gz")["rows"]
    assert sum(map(len,runs.values()))==29
    for name,group in runs.items():
        for r in group:
            a,b=r["passive"],r["counter"]
            assert b["whole"]<a["whole"] and b["held"]<a["held"]
            assert b["peak_joint"]<35 and b["powers"][0]>=8
            assert b["hold_after_last"]<a["hold_after_last"]*.5


def test_optical_estimate_no_future_frames_or_ball_fields():
    row=read("loaded-000.json.gz")["groups"]["carry"][0]
    log=row["log"]
    k=row["start"]
    clean=marks.read(log)
    assert clean is not None and marks.decide([clean])["nearest"]=="desk"
    for entry in log:
        for frame in entry[4]:
            frame.pop("ball",None)
            frame.pop("wrist",None)
    np.testing.assert_array_equal(clean,marks.read(log[:k+20]))
    j=next(i for i in range(k,k+20) if log[i][4])
    log[j][4][0]["processed"]=log[j][0]+.001
    with pytest.raises(ValueError,match="future"):
        marks.read(log)


def test_optical_rejects_unbracketed_data_and_ties():
    assert marks.decide([None])["choice"] is None
    assert marks.decide([np.ones((5,3,2))])["choice"] is None
    with pytest.raises(ValueError,match="unbracketed"):
        marks.loss([0.,.1],np.zeros((2,3)),[.02],[0.])


def test_optical_selection_and_controls():
    scores=json.loads((lab.ROOT/"optics.json").read_bytes())
    assert scores["models"]["unloaded"]["selected"]==2873
    assert scores["models"]["rigid"]["selected"]==3524
    assert scores["models"]["001"]["best"]["later"]["joint"]==1
    for name in ("000","001"):
        data=read("loaded-"+name+".json.gz")
        assert data["detail"]["reads"]==2*64*60
        for key in ("carry","fixed"):
            records=data["groups"][key]
            assert len(records)==64
            if key=="fixed":
                assert all(r["before"]==r["after"] and r["trace"]==r["retained"] for r in records)
