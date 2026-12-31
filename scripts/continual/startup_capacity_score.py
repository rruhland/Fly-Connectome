"""CL1945. Mechanical examples only. Never control a release using these choices."""
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import startup_capacity as search, directional_response_score as body
from .directional_response_score import pair, old, train, films, sessions, study

ROOT = Path("artifacts/cl1945_startup_capacity")
RESULT = ROOT/"results.json.gz"
ARMS = ("signed","delay","lead")
CHOICES = ("broad","shared","specific")


def landscape(ex,curve,wave):
    law,i,f,e,ref = ex
    p = e["p"][0].copy()
    p[31:58] = (body.normalize(curve)[0]*p[39:58:9,None]).ravel()
    if not wave:
        p[106] = 0.
    return dict(e,p=[p])


def issue(play,e,proposals):
    x = search.requests(e["x"],proposals)
    u,q = play(e["p"][0],e,x,np.repeat(e["state"][None],len(x),axis=0))
    pair.common.validate(e,u)
    return u


def assess(pool,u,shift):
    values = []
    for e,(play,sim) in pool:
        p = pair.fit.timing.desynchronize(e["p"][0],shift)
        hits = sim(p,u,e["setup"])
        v,z,r,t = hits[:,1,:4].T
        values.append(search.value(v,z,t,e["deadline"]))
    return np.stack(values)


def roughness(u):
    jerk = np.diff(u[:,:,1:4],n=3,axis=1)
    return np.mean(jerk**2,axis=(1,2))


def search_one(pool,prior,i):
    rng = np.random.default_rng(1945000+i)
    e,(play,_) = pool[0]
    mean = np.stack([search.initial(t,e["r"]["start"]) for t in [*prior,prior[0]]])
    sd = np.full_like(mean,5.,dtype=float)
    archive = []
    for j in range(20):
        batch = search.distribution(rng,mean,sd)
        u = issue(play,e,batch.reshape(-1,len(search.TIMES),3))
        s = assess(pool,u,(0,4,0,-4)[j%4])
        a = np.vstack([s,s.min(0)])-.07*roughness(u)
        ranked = np.argsort(-a,axis=1,kind="stable")[:,:6]
        elite = batch.reshape(-1,len(search.TIMES),3)[ranked]
        archive.extend(elite[:,0])
        mean = .8*elite.mean(1)+.2*mean
        sd = np.maximum(.55,.6*elite.std(1)+.4*sd)
    w = np.array(archive)
    u = np.vstack([prior,issue(play,e,w)])
    v = np.stack([assess(pool,u,k) for k in (-6,0,6)])
    # A 45 mm miss anywhere gets less value than any success at all three shifts.
    good = (v>=12.-1.e-8).all(0)
    scores = 100*good+v.min(0)+.12*v.mean(0)-.035*roughness(u)
    shared = (scores.min(0)+.08*scores.mean(0)).argmax()
    specific = scores.argmax(1)
    return dict(w=w,values=v,shared=shared,specific=specific),u


def verify(ex,curve,engine,ref,wave,j,choice,commands):
    e = landscape(ex,curve,wave)
    p = e["p"][0]
    play,sim = engine
    indices = [j,choice["shared"],choice["specific"][j]]
    u = [np.array(ex[3]["tape"],float).copy() for _ in indices]
    u[0][:,1:4] = ref["pitch"]
    for m,k in enumerate(indices[1:],1):
        u[m] = commands[k].copy()
        if k>=3:
            np.testing.assert_array_equal(u[m],issue(play,e,choice["w"][k-3:k-2])[0])
    u = np.array(u)
    pair.common.validate(e,u)
    a,b = pair.common.grade(sim,e,u)
    np.testing.assert_array_equal(a[:,0],ref["shifts"])
    hits = sim(p,u,e["setup"])
    out = {}
    for k,key in enumerate(CHOICES):
        measured = body.measured(p,u[k],curve)
        start,stop = e["r"]["start"],e["stop"]
        motion = train.grade.prior.verifier.quality.movement(u[k],measured[:-1,1:4],start,stop,ex[2])
        out[key] = dict(n=a[6,k],high=b[6,k],floor=a[:,k].min(),strong=b[:,k].min(),
                        timing=a[:,k],upper=b[:,k],hits=hits[k,:3,:5],motion=motion,
                        pitch=u[k,:,1:4].astype(int))
    return out


def main():
    files = [ROOT/"PROTOCOL.md",Path(__file__),study.RESULT,old.prior.fitpath("rehearsal"),
             Path(search.__file__),Path(study.__file__),Path(body.__file__),
             *(Path(m.__file__) for m in (pair,old,train,train.grade,pair.fit.motor,pair.fit.law,
               pair.common,pair.run,train.grade.prior.verifier.quality)),pair.run.CPP]
    rows = []
    data = pair.read(study.RESULT)
    curves = {k:np.array(data["curves"][k]) for k in ARMS}
    cpp,probe = pair.run.CPP,pair.probe
    with ExitStack() as stack:
        engines = {}
        for k,curve in curves.items():
            stack.enter_context(patch.object(pair.run,"CPP",cpp))
            stack.enter_context(patch.object(pair,"probe",probe))
            engines[k] = stack.enter_context(body.runtime(curve))
        for ex in old.challenge(old.weak,files):
            law,i,f,e,_ = ex
            row = dict(i=i,panel=law,start=e["r"]["start"])
            rows.append(row)
            if row["start"] is None:
                continue
            pool = [(landscape(ex,c,False),engines[k]) for k,c in curves.items()]
            prior = np.repeat(e["tape"][None].astype(float),3,axis=0)
            for j,k in enumerate(ARMS):
                prior[j,:,1:4] = data["rows"][k+"_plain"][i]["broad"]["pitch"]
            best,u = search_one(pool,prior,i)
            row.update(best)
            for wave in (False,True):
                for j,k in enumerate(ARMS):
                    key = k if wave else k+"_plain"
                    ref = data["rows"][key][i]["broad"]
                    row[key] = verify(ex,curves[k],engines[k],ref,wave,j,best,u)
            print(i,law,[[int(row[k+"_plain"][q]["floor"]) for q in CHOICES] for k in ARMS],pair.cpu(),flush=True)
    sessions.base.write(RESULT,dict(rows=rows,pins=films.src.pins(files),cpu=pair.cpu()))


if __name__=="__main__":
    main()
