"""CL1922. Check every replay against the original and test wrong rate histories."""
from pathlib import Path

import numpy as np

from . import inertial_rate_score as ref, joint_echo_fit as study
from .joint_echo_fit import actor,train,pair,sessions,films,fit,MODEL,RESULT
from .inertial_rate_score import audit, motion_alternative

ROLES = ("base","time","live","erase","borrow","frozen")


def rates(e,u):
    return np.diff(u[e["r"]["start"]-1:e["stop"],1:4],axis=0)


def bank(items,w,play):
    prior = []
    for law,i,film,e in items:
        if i%6>=4:
            continue
        x = actor.control(e["mixed"],e["horizon"],w[None])
        u,_ = play(e["p"][0],e,x,e["state"][None].copy())
        prior.append((film["seed"],e["horizon"],rates(e,u[0])))
    return prior


def replay(law,i,film,e,weights,prior,play,sim,old):
    w,t = weights
    blank = w.copy()
    blank[-actor.HISTORY:] = 0.
    mixed,h = e["mixed"],e["horizon"]
    donor,_,v = min((r for r in prior if r[0]!=film["seed"]), key=lambda r:abs(r[1]-h))
    x = np.concatenate((mixed[None],actor.control(mixed,h,np.stack([t,w,blank])),
                        actor.control(mixed,h,w[None],v)))
    u,q,slots = train.grade.evaluate(e,film,x,play,sim)
    uf,qf,fix = train.grade.evaluate(e,film,x[2:3],play,sim,"fixed")
    u,q = np.vstack([u,uf]),np.vstack([q,qf])
    slots.extend(fix)
    p, = e["p"]
    # Independent replay using the now-known actual rates, over the original formula.
    derived = actor.control(mixed,h,w[None],rates(e,u[2]))
    recovered,_ = play(p,e,derived,e["state"][None].copy())
    np.testing.assert_array_equal(u[2],recovered[0])
    np.testing.assert_array_equal(u[0,:,1:4],old["pitch"])
    np.testing.assert_array_equal(slots[0]["shifts"],old["shifts"])
    np.testing.assert_array_equal(slots[0]["hits"][slots[0]["hits"][:,3]>0,:5],old["hits"])
    k = e["r"]["start"]
    stop = e["stop"]
    lower = k+int(np.floor(h+2))+1
    assert (u[:5,:lower]==u[0,:lower]).all()
    low,high = pair.common.grade(sim,e,u)
    for j,s in enumerate(slots):
        np.testing.assert_array_equal(s["shifts"],low[:,j])
        s.update(pitch=u[j,:,1:4].astype(int),upper=high[:,j],complete=None)
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        if stop<len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(u[j]),1:4],q[j],rtol=0.,atol=1.e-8)
            s["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
    return dict(panel=law,i=i,seed=film["seed"],start=k,stop=stop,deadline=e["deadline"],h=h,
                donor=donor,first_allowed=lower,**dict(zip(ROLES,slots,strict=True)))


def grades(rows,k):
    s = audit.stats(rows,k)
    s["first"] = sum(r[k]["n"] for r in rows if r["i"]%6==0)
    s["robust"] = [sum(r[k]["floor"]>=j for r in rows) for j in range(1,9)]
    s["law"] = {m:sum(r[k]["n"] for r in rows if r["panel"]==m) for m in ("speed","constant")}
    s["changed"] = sum(not np.array_equal(r[k]["pitch"],r["base"]["pitch"]) for r in rows)
    return s


def main():
    files = [*study.files(),MODEL,Path(__file__),Path(ref.__file__),Path(motion_alternative.__file__),
             Path(audit.__file__),Path(ref.compare.__file__),Path(ref.test.__file__),ref.RESULT]
    data = pair.read(MODEL)
    weights = np.array([data[m]["w"] for m in ("live","time")])
    rows = dict(practice=[],later=[],transfer=[])
    refs = pair.read(ref.RESULT)["rows"]
    with study.runtime() as (play,sim):
        items = list(fit.examples(files,play,sim))
        prior = bank(items,weights[0],play)
        for name,group in (("practice",[r for r in items if r[1]%6<4]),
                           ("later",[r for r in items if r[1]%6>=4]),("transfer",ref.transfer(files))):
            saved = {(r["panel"],r["i"]):r["base"] for r in refs[name]}
            for law,i,film,e in group:
                rows[name].append(replay(law,i,film,e,weights,prior,play,sim,saved[law,i]))
            assert len(rows[name])==len(saved)
            print(name,pair.cpu(),flush=True)
    report = {name:{k:grades(row,k) for k in ROLES} for name,row in rows.items()}
    for name,g in report.items():
        for k,v in g.items():
            m = v["motion"]["measured"]
            print(name,k,v["n"],v["floor"],v["high"],v["strong"],v["reach"][:4],m["rapid"],
                  v["motion"]["issued"]["rapid"],round(m["speed"],2),round(m["jerk_per_speed"]),
                  round(v["complete"][1],3))
    sessions.base.write(RESULT,dict(rows=rows,report=report,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
