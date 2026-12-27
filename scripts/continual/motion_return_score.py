"""CL1909. Independent reissue and five-axis audit on responsive evidence."""
from pathlib import Path
import time
import numpy as np
from . import motion_return as exp, short_flight_score as source, motion_alternative
from .motion_return import fit, pair, films, sessions, ROLES, RESULT
from .phase_motor_score import actor, grade, protected


def before(a,b):
    assert a["prefix"]==b["prefix"] and a["release_z"]==b["release_z"]
    first,visual = None,None
    for j,(s,t) in enumerate(zip(a["trace"],b["trace"],strict=True)):
        if first is None:
            for key in ("obs","encoder","measured","started"):
                assert s[key]==t[key]
            if s["issued"]!=t["issued"]:
                first = j-16
        if visual is None and s["obs"]!=t["obs"]:
            visual = j-16
    return dict(first_command=first,first_visual=visual)


def verified(i,k,files,constants,screen):
    f = exp.path(i,k)
    end = time.monotonic()+120
    while not f.with_name("cost-"+f.name.removesuffix(".gz")).exists():
        if time.monotonic()>end:
            raise FileNotFoundError(f)
        time.sleep(1)
    with exp.config(i,k):
        r,proof,_,state = source.old.verify(i,exp.fresh.mode(i),files)
        assert not proof["removed"] and r["seed"]==exp.FIRST+i
        if i>=24:
            assert r["level"] is None and not any(t["started"] for t in r["trace"])
            return r,proof,None
        p = source.old.mechanics(i,r,constants)
        e = source.bench.prepare(i,r,p,state,exp.study.law("online"),screen)
    return r,proof,e


def readout(e,k):
    X = e["x"]
    if k=="base" or not e["frames"]:
        return X[None]
    h = e["frames"][0]["choice"]["originalH"]
    w = np.array([exp.policy(k)["phaseWeights"]])
    np.testing.assert_allclose([t["rateField"]["phase"] for t in e["frames"]],np.arange(len(X))-h,
                               rtol=0,atol=1.e-9)
    return actor.rates(X,h,w)


def replay(k,r,e,stop,play,sim):
    p, = e["p"]
    x = readout(e,k)
    u,q,slots = grade.evaluate(e,r,x,play,sim)
    np.testing.assert_array_equal(u[0],e["tape"])
    np.testing.assert_allclose(q[0],[t["measured"][1:4] for t in r["trace"][16:]],atol=1.e-8,rtol=0)
    h = sim(p,u,e["setup"])[0]
    np.testing.assert_allclose(h[h[:,3]>0,:5],np.array(e["r"]["expected"]).reshape(-1,5),
                               rtol=0,atol=1.e-7)
    for field,mm in (("n",45),("high",50)):
        assert slots[0][field]==source.old.check.count(r,mm)
    uf,qf,frozen = grade.evaluate(e,r,x,play,sim,"fixed")
    low,high = pair.common.grade(sim,e,np.vstack([u,uf]))
    for j,(s,v,m) in enumerate(zip(slots+frozen,[u[0],uf[0]],[q[0],qf[0]],strict=True)):
        np.testing.assert_array_equal(low[:,j],s["shifts"])
        s.update(pitch=v[:,1:4].astype(int),upper=high[:,j],complete=None,own=s["motion"])
        s["hits"] = s["hits"][s["hits"][:,3]>0,:5]
        start,end = e["r"]["start"],e["stop"]
        if start is None:
            continue
        s["motion"] = grade.prior.verifier.quality.movement(v,m,start,stop,r)
        if end < len(v):
            tape = np.pad(v,((0,max(0,end+16-len(v))),(0,0)),mode="edge")
            measured = motion_alternative.measured(p,tape)
            np.testing.assert_allclose(measured[:len(v),1:4],m,atol=1.e-8,rtol=0)
            s["complete"] = np.linalg.norm(np.diff(measured[end:end+16],axis=0),axis=1).sum()
    return dict(slots[0],fixed=frozen[0],start=e["r"]["start"],stop=e["stop"],deadline=e["deadline"],
                params=p,state=e["state"])


def main():
    files = [*exp.inputs(),Path(__file__),*(Path(m.__file__) for m in
             (source,actor,fit.study,grade,source.old,source.bench,motion_alternative,pair.common))]
    constants = source.old.archive.sim.constants()
    screen = source.bench.governor.screen.weights()
    rows,holds,proofs = [],[],[]
    with pair.runtime() as (play,sim):
        for i in range(26):
            batch = [verified(i,k,files,constants,screen) for k in ROLES]
            refs = [before(batch[0][0],f) for f,_,e in batch]
            proofs.append([t[1] for t in batch])
            if i>=24:
                assert all(t["first_command"] is None for t in refs)
                holds.append(i)
                continue
            stop = min(e["stop"] for _,_,e in batch)
            start = batch[0][2]["r"]["start"]
            row = dict(panel="original",i=i,seed=exp.FIRST+i,level=exp.profile(i)[4],start=start,stop=stop)
            for j,k in enumerate(ROLES):
                r,_,e = batch[j]
                assert e["r"]["start"]==start
                s = replay(k,r,e,stop,play,sim)
                row[k] = dict(s,**refs[j])
            rows.append(row)
            print(i,[row[k]["n"] for k in ROLES],pair.cpu(),flush=True)
    report = {k:fit.study.stats(rows,k) for k in ROLES}
    sessions.base.write(RESULT,dict(rows=rows,report=report,holds=holds,proofs=proofs,pins=films.src.pins(files),
                        generation=sum(s["cpu"] for a in proofs for s in a),cpu=pair.cpu()))


if __name__=="__main__":
    main()
