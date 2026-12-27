"""CL1910. Same-decision comparisons and separate reissue of the responsive branch."""
from dataclasses import asdict
from pathlib import Path
import numpy as np
import scipy.special  # Load before the historical simulator import chain.

from . import low_return_panel as panel, motion_return_score as prior, short_lift
from .low_return_panel import actor, ROLE, ROOT, RESULT
from .motion_return_score import pair, films, exp, source, grade, motion_alternative

ROLES = (*actor.ROLES,"responsive")
SUMMARY = ROOT/"summary.json"


def batch(e,req,shifts,weights):
    x = e["x"]
    if not e["frames"]:
        assert req is None
        return np.repeat(x[None],len(shifts),axis=0)
    h = e["frames"][0]["choice"]["originalH"]
    raw = prior.actor.rates(x,h,weights)[0]
    out = np.repeat(raw[None],len(shifts),axis=0)
    for j,d in enumerate(shifts.values()):
        if d:
            k = req.index
            assert e["frames"][k]["obs"]["now"]==req.at
            assert abs(h-k-30*(req.motor-req.at))<1.e-9 and abs(d)<=1.
            out[j,k:] = prior.actor.rates(x,h+d,weights)[0,k:]
    return out


def grade_batch(e,film,req,shifts,weights,play,sim):
    p, = e["p"]
    x = batch(e,req,shifts,weights)
    u,q,slots = grade.evaluate(e,film,x,play,sim)
    # First member is the actual recorded play, whether donor or new.
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in film["trace"][16:]],atol=1.e-8,rtol=0.)
    h = sim(p,u,e["setup"])
    np.testing.assert_allclose(h[0,h[0,:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),
                               rtol=0.,atol=1.e-7)
    for key,mm in (("n",45),("high",50)):
        assert slots[0][key]==source.old.check.count(film,mm)
    low,high = pair.common.grade(sim,e,u)
    stop = e["stop"]
    for j,s in enumerate(slots):
        np.testing.assert_array_equal(low[:,j],s["shifts"])
        s.update(upper=high[:,j],pitch=u[j,:,1:4].astype(int),complete=None)
        s["hits"] = h[j,h[j,:,3]>0,:5]
        if s["first"] is not None:
            assert s["first"]>=e["r"]["start"]+1+req.index
        if e["r"]["start"] is not None and stop<len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(u[j]),1:4],q[j],atol=1.e-8,rtol=0.)
            s["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
    return dict(zip(shifts,slots,strict=True)), h, u, q


def timetable(memory,r,film,constants):
    views = film["detections"]
    shifts = memory.shifts(r,*constants)
    predicted = memory.predict(r,*constants)
    note = dict(seen=len(memory.errors),shifts=shifts,predicted=predicted)
    note["lesson"] = memory.update(views,r)
    # Contact times are scorer-only. No score enters memory.
    contacts = film["contacts"]
    second = contacts[1]["time"] if len(contacts)>1 else None
    note["second"] = second
    if r is not None and second is not None:
        note["lead_ms"] = 1000*(second-r.at)
        note["error_ms"] = {k:1000*(t-second) for k,t in predicted.items()}
    return note


def attempt(i,mem,own,files,constants,weights,physical,screen,play,sim):
    donor,_ = panel.source.load(exp.path(i,ROLE),files)
    assert donor["seed"]==exp.FIRST+i
    req = panel.request(donor)
    issued = timetable(mem,req,donor,constants)
    with exp.config(i,ROLE):
        state = source.old.audit.initial(donor)["table"]
        p = source.old.mechanics(i,donor,physical)
        e = source.bench.prepare(i,donor,p,state,exp.study.law("online"),screen)
    results,h,u,q = grade_batch(e,donor,req,issued["shifts"],weights,play,sim)
    start = e["r"]["start"]
    shift = own.shifts(req,*constants)["carry"]
    if shift:
        actual,_ = panel.source.load(panel.path(i),files)
        panel.prefix(donor,actual,req)
        with panel.config(i,req,shift):
            f = source.bench.prepare(i,actual,p,state,exp.study.law("online"),screen)
        assert f["r"]["start"]==start
        responsive,b,v,z = grade_batch(f,actual,req,{"responsive":shift},weights,play,sim)
        changes = prior.before(donor,actual)
        if changes["first_command"] is not None:
            assert changes["first_command"]>=start+req.index
    else:
        actual,f,b,v,z = donor,e,h[:1],u[:1],q[:1]
        responsive = dict(responsive=dict(results["base"]))
        changes = dict(first_command=None,first_visual=None)
    lesson = timetable(own,req,actual,constants)
    results.update(responsive)
    end = min(e["deadline"],f["deadline"])
    stop = min(e["stop"],f["stop"])
    common = {}
    for k,y,m,c,record in (("base",u,q,h,donor),("responsive",v,z,b,actual)):
        common[k] = dict(n=short_lift.counts(c,end)[0][0],high=short_lift.counts(c,end,50)[0][0],
                         motion=grade.prior.verifier.quality.movement(y[0],m[0],start,stop,record))
    return dict(i=i,panel="original",seed=donor["seed"],start=start,stop=e["stop"],actual_stop=f["stop"],
                deadline=e["deadline"],actual_deadline=f["deadline"],common=common,
                request=asdict(req) if req is not None else None,recorded=issued,live=lesson,**changes,**results)


def forecast(rows,k):
    active = [r for r in rows if r["recorded"].get("lead_ms",0)>0]
    if not active:
        return dict(n=0)
    errors = np.array([[abs(r["recorded"]["error_ms"][j]) for r in active]
                       for j in (k,"carry","base")])
    diff = errors[0]-errors[1]
    omit = [diff[[r["i"]//6!=g for r in active]].mean() for g in range(4)]
    return dict(n=len(active),mae=errors[0].mean(),improved=sum(errors[0]<errors[2]-1.e-6),
                worse=sum(errors[0]>errors[2]+1.e-6),carry_gain_min=min(omit))


def detail(rows,k):
    s = grade.stats(rows,k)
    values = [r[k] for r in rows]
    tail = [a["complete"] for a in values if a["complete"] is not None]
    s.update(high_shifts=np.sum([a["upper"] for a in values],axis=0),
             all_shifts=np.sum([a["shifts"] for a in values],axis=0),
             mean_complete=np.mean(tail) if tail else None,
             gains_vs_carry=[sum(r["carry"][key]-r[k][key] for r in rows if r["i"]//6!=g)
                             for key in ("n","high") for g in range(4)],
             slots=[[sum(r[k][key] for r in rows if r["i"]%6==j) for j in range(6)] for key in ("n","high")],
             clipped=sum(abs(r["live" if k=="responsive" else "recorded"]["shifts"]
                             ["carry" if k=="responsive" else k])>=1. for r in rows))
    s["modified"] = sum(not np.array_equal(v["pitch"],r["base"]["pitch"]) for v,r in zip(values,rows,strict=True))
    return s


def report(rows):
    visible = [r for r in rows if r["request"]]
    valid = [r for r in visible if "lead_ms" in r["recorded"]]
    timely = [r for r in valid if r["recorded"]["lead_ms"]>0]
    common = {}
    for k in ("base","responsive"):
        members = [r["common"][k] for r in rows]
        common[k] = dict(n=sum(t["n"] for t in members),high=sum(t["high"] for t in members),
                         motion=grade.prior.verifier.continuity(members,"motion"))
    return dict(count=len(rows),issued=len(visible),no_target=len(visible)-len(valid),late=len(valid)-len(timely),
                fitted=sum(r["request"]["fitted"] for r in visible),
                lessons={j:sum(r[j]["lesson"] is not None for r in rows) for j in ("live","recorded")},
                first=forecast([r for r in rows if not r["recorded"]["seen"]],"base"),
                later={k:forecast([r for r in rows if r["recorded"]["seen"]],k) for k in actor.ROLES},
                mechanics={k:detail(rows,k) for k in ROLES},common=common,
                stop_changes=sum(r["stop"]!=r["actual_stop"] for r in rows))


def main():
    constants = panel.calibrate()
    files = [panel.PLAN,panel.FIXED,panel.JS,Path(__file__),*exp.inputs(),Path("scripts/continual/drive_loop.cpp"),
             *(Path(m.__file__) for m in (panel,panel.source,actor,actor.clock,actor.clock.cue,actor.arc_credit,
                                           prior,prior.actor,short_lift,source,source.old,source.bench,grade,
                                           pair.common,motion_alternative))]
    physical = source.old.archive.sim.constants()
    screen = source.bench.governor.screen.weights()
    weights = np.array([exp.policy(ROLE)["phaseWeights"]])
    rows,holds = [],[]
    with pair.runtime() as (play,sim):
        for i in range(24):
            if i%6==0:
                mem,own = actor.Memory(),actor.Memory()
            row = attempt(i,mem,own,files,constants,weights,physical,screen,play,sim)
            rows.append(row)
            print(i,[row[k]["n"] for k in ROLES],pair.cpu(),flush=True)
        for i in (24,25):
            r,_ = panel.source.load(exp.path(i,ROLE),files)
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
            assert not r["contacts"] and panel.request(r) is None
            holds.append(r["seed"])
    summary = report(rows)
    panel.source.save(RESULT,dict(rows=rows,holds=holds,pins=films.src.pins(files)))
    panel.source.save(SUMMARY,summary)


if __name__=="__main__":
    main()
