"""CL1918. Reissue on CL1902 then on independent CL1916 mixed observations."""
from pathlib import Path
import numpy as np
from . import inertial_rate_fit as fit, recognize_motion as test, recognize_motion_score as compare
from . import phase_motor_score as audit, motion_alternative
from .inertial_rate_fit import MODEL,RESULT,actor,study,train,pair,films,sessions

ROLES = ("base","rehearsal","regression","active","fixed")


def transfer(files):
    files.append(test.RESULT)
    screen = train.source.bench.governor.screen.weights()
    for row in pair.read(test.RESULT)["rows"]:
        i,k = row["i"],row["panel"]
        path = test.path(i,"mixed",k)
        files.append(path)
        film, = pair.read(path)
        rec = row["mixed"]
        p,m = map(np.array,[rec["params"],rec["state"]])
        with test.config(i,"mixed",k):
            e = train.source.bench.prepare(i,film,p,m,test.study.law("online"),screen)
        e.update(setup=pair.fit.law.calibration(k,.62,2.,0.),
                 horizon=e["frames"][0]["choice"]["originalH"],
                 mixed=compare.readout(e,"mixed")[0],control=compare.readout(e,"rehearsal")[0])
        assert row["seed"]==film["seed"] and e["stop"]==rec["stop"]
        yield k,i,film,e


def replay(law,i,film,e,w,play,sim):
    x = actor.control(e["x"],e["horizon"],w)
    all_x = np.vstack([e["mixed"][None],e["control"][None],x])
    p, = e["p"]
    u,q,slots = train.grade.evaluate(e,film,all_x,play,sim)
    uf,qf,fix = train.grade.evaluate(e,film,x[-1:],play,sim,"fixed")
    u,q = np.vstack([u,uf]),np.vstack([q,qf])
    slots.extend(fix)
    low,high = pair.common.grade(sim,e,u)
    for j,s in enumerate(slots):
        np.testing.assert_array_equal(s["shifts"],low[:,j])
        s.update(pitch=u[j,:,1:4].astype(int),upper=high[:,j],complete=None)
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        stop = e["stop"]
        if stop<len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(u[j]),1:4],q[j],rtol=0.,atol=1.e-8)
            s["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
    return dict(panel=law,i=i,seed=film["seed"],start=e["r"]["start"],stop=e["stop"],
                **dict(zip(ROLES,slots,strict=True)))


def main():
    files = [Path(m.__file__) for m in (fit,actor,audit,compare,test,motion_alternative,study)]
    data = pair.read(MODEL)
    files.extend([MODEL,fit.MIXED,study.ROOT/"distilled_scores.json.gz"])
    warm = {(r["panel"],r["i"]):r for r in pair.read(files[-1])["rows"]}
    w = np.array([data["pool"][0],data["w"]])
    rows = dict(practice=[],later=[],transfer=[])
    with pair.runtime() as (play,sim):
        for law,i,film,e in fit.examples(files,play,sim):
            r = replay(law,i,film,e,w,play,sim)
            for key,ref in (("base","mixed"),("rehearsal","rehearsal")):
                np.testing.assert_array_equal(r[key]["pitch"],warm[law,i][ref]["pitch"])
            rows["practice" if i%6<4 else "later"].append(r)
        for law,i,film,e in transfer(files):
            r = replay(law,i,film,e,w,play,sim)
            np.testing.assert_array_equal(r["base"]["pitch"],e["tape"][:,1:4])
            rows["transfer"].append(r)
    report = {name:{k:audit.stats(row,k) for k in ROLES} for name,row in rows.items()}
    for name,g in report.items():
        for k,v in g.items():
            m = v["motion"]["measured"]
            print(name,k,v["n"],v["floor"],v["high"],v["strong"],v["reach"][:3],m["rapid"],
                  v["motion"]["issued"]["rapid"],round(m["speed"],2),round(m["jerk_per_speed"]),
                  round(v["complete"][1],3))
    sessions.base.write(RESULT,dict(rows=rows,report=report,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
