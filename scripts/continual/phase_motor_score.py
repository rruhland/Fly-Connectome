"""CL1907. Score all offers, including misses and holds, at both timing margins."""
from pathlib import Path
import numpy as np
from . import phase_motor_fit as train, reversal_margin_replay as transfer, motion_alternative
from .phase_motor_fit import actor, grade, pair, sessions, films, MODEL, RESULT

ROLES = ("base","imitate","zero","fixed","clock","neutral")


def evaluate(law,i,film,e,model,play,sim):
    first = e["r"]["start"]
    X = e["x"]
    h = e["frames"][0]["choice"]["originalH"] if first is not None else 0.
    w = np.asarray([model["results"][k]["w"] for k in ROLES[1:3]])
    pick = model["selected"]
    best = w[ROLES.index(pick)-1].copy()
    clock = actor.rates(X,7.5,best[None])
    neutral = actor.rates(X,h,best[None])
    neutral[:,:,3::11] = 0
    batch = np.concatenate([X[None],actor.rates(X,h,w),clock,neutral])
    u,q,slots = grade.evaluate(e,film,batch,play,sim)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[r["measured"][1:4] for r in film["trace"][16:]],rtol=0.,atol=1.e-8)
    k = ROLES.index(pick)
    uf,qf,fr = grade.evaluate(e,film,batch[k:k+1],play,sim,"fixed")
    u,q = (np.concatenate((a[:3],b,a[3:])) for a,b in ((u,uf),(q,qf)))
    slots[3:3] = fr
    p, = e["p"]
    hit = sim(p,u[:1],e["setup"])[0]
    np.testing.assert_allclose(hit[hit[:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),
                               atol=1.e-7,rtol=0)
    low,high = pair.common.grade(sim,e,u)
    if first is not None:
        fast = train.metrics(e,q,u,film)
    for j,s in enumerate(slots):
        s.update(upper=high[:,j],pitch=u[j,:,1:4].astype(int),complete=None)
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        np.testing.assert_array_equal(low[:,j],s["shifts"])
        if first is None:
            assert s["n"]==0
            continue
        m = s["motion"]
        a = m["measured"]["axes"]["arm"]
        if a["speed"]:
            np.testing.assert_allclose(fast[:,j],[m["measured"]["rapid"],m["issued"]["rapid"],
                                       a["speed"],a["jerk_per_speed"]],atol=1.e-7)
        stop = e["stop"]
        if stop < len(u[j]):
            tape = np.pad(u[j],((0,max(0,stop+16-len(u[j]))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(q[j]),1:4],q[j],atol=1.e-8,rtol=0.)
            s["complete"] = np.linalg.norm(np.diff(measured[stop:stop+16],axis=0),axis=1).sum()
    return dict(panel=law,i=i,seed=film["seed"],h=h,start=first,stop=e["stop"],
                **dict(zip(ROLES,slots,strict=True)))


def protected(base,alt):
    if alt["n"]<=base["n"]:
        return False
    a,b = base["motion"],alt["motion"]
    u,v = (m["measured"]["axes"]["arm"] for m in (a,b))
    return bool(all((np.asarray(alt[k])>=base[k]).all() for k in ("shifts","upper"))
                and all(b[k]["rapid"]<=a[k]["rapid"] for k in ("measured","issued"))
                and u["speed"] and v["speed"] and abs(v["speed"]/u["speed"]-1)<=.05
                and v["jerk_per_speed"]<=u["jerk_per_speed"])


def stats(rows,k):
    s = grade.stats(rows,k)
    groups = {}
    strict = []
    for r in rows:
        g = r["i"]//(6 if r["panel"] in ("constant","speed","varied") else 4)
        groups[g] = groups.get(g,0)+r[k]["n"]-r["base"]["n"]
        if protected(r["base"],r[k]):
            strict.append([r["panel"],r["i"],g])
    tails = [r[k]["complete"] for r in rows if r[k]["complete"] is not None]
    s.update(groups=groups,omit=sum(groups.values())-max(groups.values()),strict=strict,
             complete=[len(tails),np.mean(tails) if tails else None])
    return s


def main():
    model = pair.read(MODEL)
    paths = [MODEL,Path(__file__),Path(transfer.__file__),Path(transfer.earlier.__file__),
             Path(motion_alternative.__file__),*train.inputs()]
    rows = {}
    holds = []
    with pair.runtime() as (play,sim):
        for name in ("practice","later"):
            rows[name] = [evaluate(*t,model,play,sim) for t in train.examples(paths,name=="practice")]
            print(name,pair.cpu(),flush=True)
        for name,i,film,e in transfer.examples(paths):
            if e is None:
                holds.append([name,i])
                continue
            rows.setdefault(name,[]).append(evaluate(name,i,film,e,model,play,sim))
    report = {n:{k:stats(v,k) for k in ROLES} for n,v in rows.items()}
    sessions.base.write(RESULT,dict(rows=rows,holds=holds,report=report,cpu=pair.cpu(),
                                    selected=model["selected"],pins=films.src.pins(paths)))
    print("Done",pair.cpu())


if __name__=="__main__":
    main()
