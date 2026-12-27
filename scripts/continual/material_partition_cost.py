"""CL1903. Hindsight choice with per-release physical and motion constraints."""
from pathlib import Path
import numpy as np
from . import material_partition as audit, repeat_damping as exp
from .repeat_damping import pair, films, sessions

ROOT = audit.ROOT
RESULT = ROOT/"motion.json.gz"
ROLES = audit.audit.actor.ROLES
LEVELS = ("scores","turns","jerk","tail")


def permitted(ref,changed):
    a,b = ref["motion"],changed["motion"]
    x,y = (v["measured"]["axes"]["arm"] for v in (a,b))
    turns = all(b[s]["rapid"]<=a[s]["rapid"] for s in ("issued","measured"))
    jerk = .95*x["speed"]<=y["speed"]<=1.05*x["speed"] and y["jerk_per_speed"]<=x["jerk_per_speed"]
    tail = changed["complete"]<=ref["complete"]+1.e-10
    return turns,jerk,tail


def compare(row,film,sim):
    tape = np.rint(np.asarray([t["issued"] for t in film["trace"][16:]])*(4096/360))
    u = np.repeat(tape[None],len(ROLES),axis=0)
    u[:,:,1:4] = np.array([row[k]["pitch"] for k in ROLES])
    np.testing.assert_array_equal(tape,u[0])
    e = dict(p=[np.asarray(row["params"])],deadline=row["deadline"],
             setup=pair.fit.law.calibration(row["panel"],.62,2.,0.))
    out = pair.common.grade(sim,e,u)
    feasible = []
    for j,k in enumerate(ROLES):
        trial = row[k]
        np.testing.assert_array_equal(out[0,:,j],trial["shifts"])
        assert trial["strong"]==out[1,:,j].min() and trial["high"]==out[1,6,j]
        flags = [(out[:,:,j]>=out[:,:,0]).all(),*permitted(row["base"],trial)]
        feasible.append(np.logical_and.accumulate(flags))
    assert np.all(feasible[0])
    return np.transpose(feasible),out


def determine(conditions,out):
    result = {}
    for name,n in (("endpoints",2),("menu",len(ROLES))):
        totals = {}
        for j,level in enumerate(LEVELS):
            usable = conditions[:,j,:n]
            valid = np.where(usable,out[:,0,6,:n],-100)
            independent = valid.max(1)
            common = valid.sum(0).max()
            totals[level] = dict(shared=common,separate=independent.sum(),eligible=usable.sum(1),
                                 best=[ROLES[k] for k in valid.argmax(1)])
        result[name] = totals
    return result


def main():
    files = [audit.audit.RESULT,audit.RESULT,ROOT/"COST.md",Path(__file__),
             *(Path(m.__file__) for m in (audit,exp,pair,pair.fit.law,pair.common))]
    old = pair.read(audit.audit.RESULT)["rows"]
    cases = []
    with pair.runtime() as (_,sim):
        for i in range(24):
            paths = [exp.path(i,k) for k in audit.LAWS]
            files.extend(paths)
            films0 = [pair.read(p)[0] for p in paths]
            ctl = [old[k][i] for k in audit.LAWS]
            tests = [compare(r,f,sim) for r,f in zip(ctl,films0,strict=True)]
            cond,out = [np.asarray(x) for x in zip(*tests,strict=True)]
            prefix = 0
            for a,b in zip(*(f["trace"] for f in films0),strict=True):
                if any(a[k]!=b[k] for k in ("obs","issued","encoder")):
                    break
                prefix += 1
            cases.append(dict(seed=ctl[0]["seed"],prefix=prefix,conditions=cond,scores=out,
                              **determine(cond,out)))
    summary = {name:{k:{metric:sum(r[name][k][metric] for r in cases) for metric in
                          ("shared","separate")} for k in LEVELS} for name in ("endpoints","menu")}
    sessions.base.write(RESULT,dict(rows=cases,summary=summary,cpu=pair.cpu(),pins=films.src.pins(files)))


if __name__=="__main__":
    main()
