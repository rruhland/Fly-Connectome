"""CL1976. Use the fast native tape engine for offline physical variations."""
from pathlib import Path
from time import process_time
import os
import sys
from unittest.mock import patch
import numpy as np

from . import rival_lattice as policy, rival_endpoint_transfer as last
from .rival_endpoint_native import history
from .rival_endpoint_transfer import study

ROOT = Path("artifacts/cl1976_rival_lattice")
PLAN = ROOT/"PROTOCOL.md"
PRACTICE = ROOT/"practice.npz"


def locations(f,rng):
    x = rng.uniform([.096,.130,.170,.210,.265],[.128,.170,.210,.265,.34])
    return np.r_[f[0],x*np.sign(f[0])]


def shifted(a,cut,dx):
    if not dx:
        return cut
    cut.restore(a)
    a.ball[0]+=dx
    return type(cut).capture(a,cut.args)


def generate():
    sys.setrecursionlimit(7000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from . import recovery_clock as clock,body_start as body, braking_credit as job
    t0=process_time()
    engine=job.fork.engine.native.advance
    files={Path(__file__),PLAN,last.TRANSFER,last.OUT,*[Path(x.__file__) for x in
           (t,t.A,long,body,job,job.fork,job.fork.engine,engine,job.engine.access,clock,
            policy,study,last,study.old,study.history,study.policy)]}
    files.add(long.C.L.F.CPP)
    core,=os.sched_getaffinity(0)
    a,hand,sim,stock,guard=job.engine.access.setup(t,core,np.zeros(3))
    limits=hand.limits[:,:5]
    reader=study.model(files)
    rng=np.random.default_rng(197601)
    rows=[]
    try:
        with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),
              patch.object(engine,"LEAD",14)):
            for key,early,s,trial,f in study.historical(909,files):
                ref=np.asarray(trial["ref"])
                state,reason,q=clock.progress(a,hand,long,guard,early,s,np.asarray(trial["prefix"]))
                assert not reason
                np.testing.assert_array_equal(q,trial["history"])
                native=body.restore(state,a,hand,long)
                assert not native.received
                for j,x in enumerate(locations(f,rng)):
                    shifted_cut=shifted(a,native,x-f[0])
                    query=f.copy()
                    query[0]=x
                    code=reader.read(query,ref,*last.OPTION)
                    z=policy.fields(rng)
                    tapes=np.asarray([policy.issue(v,code,ref,query,limits) for v in z])
                    assert np.max(np.abs(tapes))<=.8
                    batch=tapes if j else np.concatenate((np.array(trial["tape"])[None],tapes))
                    out,_=engine.extended(a,sim,shifted_cut,False,batch)
                    if not j:
                        expected=trial["actual"]["grades"][0]
                        assert bool(out["legal"][0])==expected["win"]
                        assert bool(out["approach"][0,18])==expected["hit"]
                        np.testing.assert_array_equal(out["exit"][0],expected["exit"])
                    rows.append(dict(key=(*key,j),f=query,code=code,ref=ref,q=np.array(q)[-2:],
                        z=z,jerk=np.sqrt(np.mean(np.diff(tapes,n=2,axis=1)**2,axis=(1,2))),
                        **{k:out[k][-len(z):] for k in ("legal","approach","landing","exit")}))
                print(key,len(rows),round(process_time()-t0,2),flush=True)
    finally:
        a.close()
        stock.close()
    assert len(rows)==192
    with PRACTICE.open("xb") as f:
        np.savez_compressed(f,**{k:np.array([r[k] for r in rows]) for k in rows[0]})
    import json
    with (ROOT/"practice.json").open("x") as stream:
        json.dump(dict(cpu=process_time()-t0,pins=history.pins(files|{PRACTICE})),stream,allow_nan=False)
        stream.write("\n")


if __name__=="__main__":
    generate()
