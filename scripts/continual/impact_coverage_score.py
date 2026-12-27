"""CL1926. Score earlier preparation on the original chronological development records."""
from pathlib import Path
import numpy as np
from . import impact_coverage_fit as fit, motion_return as weak, recognize_motion as strong
from . import phase_motor_score as audit, motion_alternative
from .impact_coverage_fit import MODEL,RESULT,MODES,actor,pair,train,films,sessions,prior

ROLES = ("base",*MODES,"fixed")


def challenge(exp,files):
    screen = train.source.bench.governor.screen.weights()
    files.append(exp.RESULT)
    w = np.array(pair.read(prior.fitpath("rehearsal"))["w"])
    for row in pair.read(exp.RESULT)["rows"]:
        i,k = row["i"],row["panel"]
        s = row["rehearsal"]
        args = (i,"rehearsal") if exp is weak else (i,"rehearsal",k)
        path = exp.path(*args)
        files.append(path)
        film, = pair.read(path)
        with exp.config(*args):
            e = train.source.bench.prepare(i,film,np.array(s["params"]),np.array(s["state"]),
                                           exp.study.law("online"),screen)
        if exp is strong:
            e["setup"] = pair.fit.law.calibration(k,.62,2.,0.)
        else:
            k = "soft" if row["level"]<.6 else "ordinary"
        e["horizon"] = e["frames"][0]["choice"]["originalH"] if e["frames"] else 0.
        e["control"] = prior.actor.rates(e["x"],e["horizon"],w[None])[0]
        yield k,i,film,e,s


def score(law,i,film,e,w,play,sim,ref=None):
    x = actor.apply(e["control"],e["horizon"],w)
    p, = e["p"]
    u,q,slots = train.grade.evaluate(e,film,x,play,sim)
    if ref:
        np.testing.assert_array_equal(u[0],e["tape"])
        np.testing.assert_array_equal(slots[0]["shifts"],ref["shifts"])
        np.testing.assert_allclose(q[0],[v["measured"][1:4] for v in film["trace"][16:]],atol=1e-8,rtol=0)
        h = sim(p,u[:1],e["setup"])[0]
        np.testing.assert_allclose(h[h[:,3]>0,:5],np.asarray(ref["hits"]).reshape(-1,5),atol=1e-7,rtol=0)
    uf,qf,fixed = train.grade.evaluate(e,film,x[-1:],play,sim,"fixed")
    u,q = np.vstack([u,uf]),np.vstack([q,qf])
    slots.extend(fixed)
    low,high = pair.common.grade(sim,e,u)
    for j,s in enumerate(slots):
        np.testing.assert_array_equal(s["shifts"],low[:,j])
        s.update(pitch=u[j,:,1:4].astype(int),upper=high[:,j],complete=None)
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        stop = e["stop"]
        if e["r"]["start"] is not None and stop<len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(u[j]),1:4],q[j],rtol=0.,atol=1.e-8)
            s["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
    return dict(panel=law,i=i,seed=film["seed"],start=e["r"]["start"],stop=e["stop"],
                **dict(zip(ROLES,slots,strict=True)))


def report(rows,k):
    v = train.grade.stats(rows,k)
    gains = np.zeros(4,int)
    for r in rows:
        gains[r["i"]//6] += int(r[k]["n"]>0)-int(r["base"]["n"]>0)
    m = v["motion"]["measured"]
    complete = [r[k]["complete"] for r in rows if r[k]["complete"] is not None]
    v.update(early=gains,omit_early=gains.sum()-gains.max(),
             complete=[len(complete),np.mean(complete) if complete else None])
    print(k,v["n"],v["floor"],v["high"],v["strong"],v["reach"][:3],v["displaced"][:2],
          m["rapid"],v["motion"]["issued"]["rapid"],round(m["speed"],2),round(m["jerk_per_speed"]),
          round(v["complete"][1],3),gains,flush=True)
    return v


def main():
    files = [MODEL,Path(__file__),prior.fitpath("rehearsal"),
             *(Path(m.__file__) for m in (fit,actor,prior,weak,strong,audit,motion_alternative,train.grade))]
    models = pair.read(MODEL)["models"]
    w = np.array([np.zeros(actor.SIZE),*(models[k]["w"] for k in MODES)])
    rows = {}
    with pair.runtime() as (play,sim):
        for key in ("practice","later"):
            rows[key] = [score(*t,w,play,sim) for t in fit.examples(files,key=="practice")]
        for exp in (weak,strong):
            for k,i,f,e,r in challenge(exp,files):
                rows.setdefault(k,[]).append(score(k,i,f,e,w,play,sim,r))
    reports = {}
    for key,group in rows.items():
        print(key,len(group),pair.cpu(),flush=True)
        reports[key] = {k:report(group,k) for k in ROLES}
    sessions.base.write(RESULT,dict(rows=rows,report=reports,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
