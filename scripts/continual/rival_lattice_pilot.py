"""CL1976. Measure corrections off the games used for their labels."""
from pathlib import Path
from time import process_time
import sys
import os
from unittest.mock import patch
import numpy as np

from . import rival_lattice_fit as fit, rival_lattice_train as train
from .rival_lattice_train import ROOT,PLAN,PRACTICE,history,last,study,policy

BANK=ROOT/"bank.npz"
PILOT=ROOT/"pilot.npz"
RULE=ROOT/"PRACTICE.md"
OPTIONS=[(0,0.),(0,1.5),(0,3.),(1,1.),(1,2.),(2,1.5),(2,3.),(3,1.),(3,2.)]


def motions(reader,f,ref,q,code,limits,options):
    corrections=reader.read(f,ref,q,code)
    return np.stack([policy.issue(corrections[k]*m,code,ref,f,limits) for k,m in options])


def run():
    sys.setrecursionlimit(7000)
    from scripts.experimental import tt2310_rapid_practice as t,tt1432_long_cut as long
    from . import recovery_clock as clock,body_start as body, braking_credit as job
    t0=process_time()
    engine=job.fork.engine.native.advance
    files={Path(__file__),RULE,PLAN,PRACTICE,ROOT/"practice.json",BANK,
           *[Path(x.__file__) for x in (t,t.A,long,body,job,job.fork,job.fork.engine,
             engine,job.engine.access,clock,policy,study,last,fit,train)]}
    files.add(long.C.L.F.CPP)
    p=dict(np.load(PRACTICE))
    bank=fit.build(p)
    with BANK.open("xb") as b:
        np.savez_compressed(b,**bank)
    core,=os.sched_getaffinity(0)
    a,hand,sim,stock,guard=job.engine.access.setup(t,core,np.zeros(3))
    limits=hand.limits[:,:5]
    rows=[]
    try:
        with (t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a),patch.object(engine,"LEAD",14)):
            for key,early,s,trial,f in study.historical(909,files):
                reader=fit.Readout(bank,key[0])
                ref=np.asarray(trial["ref"])
                state,reason,q=clock.progress(a,hand,long,guard,early,s,np.asarray(trial["prefix"]))
                assert not reason
                np.testing.assert_array_equal(q,trial["history"])
                native=body.restore(state,a,hand,long)
                for j in range(6):
                    i=len(rows)
                    np.testing.assert_array_equal(p["key"][i],(*key,j))
                    query=p["f"][i]
                    shifted=train.shifted(a,native,query[0]-f[0])
                    u=motions(reader,query,ref,np.asarray(q)[-2:],p["code"][i],limits,OPTIONS)
                    out,_=engine.extended(a,sim,shifted,False,u)
                    for k in ("legal","exit"):
                        np.testing.assert_array_equal(out[k][0],p[k][i,0])
                    rows.append(dict(legal=out["legal"],exit=out["exit"],landing=out["landing"],
                                     cost=np.sqrt(np.mean(np.diff(u,n=2,axis=1)**2,axis=(1,2)))))
                print(key,len(rows),np.sum([v["legal"] for v in rows],axis=0),round(process_time()-t0,2),flush=True)
    finally:
        a.close()
        stock.close()
    assert len(rows)==192
    y={k:np.array([r[k] for r in rows]) for k in rows[0]}
    print(y["legal"].reshape(-1,6,len(OPTIONS)).sum(0))
    with PILOT.open("xb") as b:
        np.savez_compressed(b,options=OPTIONS,**y)
    import json
    with (ROOT/"pilot.json").open("x") as b:
        json.dump(dict(cpu=process_time()-t0,pins=history.pins(files|{PILOT})),b)
        b.write("\n")


if __name__=="__main__":
    run()
