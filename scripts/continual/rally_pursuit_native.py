"""CL1961. Measured native joint recovery and a matched incoming shot."""
from contextlib import contextmanager
from pathlib import Path
from time import process_time
import gzip
import json
import os
import sys
import numpy as np

from . import rally_pursuit as policy, posture_reserve_native as history
from . import interior_contact_native as checked

ROOT = Path("artifacts/cl1961_rally_pursuit")
PLAN = ROOT/"PROTOCOL.md"


def save(path, data):
    with path.open("xb") as f:
        f.write(gzip.compress(json.dumps(data,allow_nan=False).encode(),mtime=0))


@contextmanager
def court(files):
    """Same CL1905 delivery, on the assigned CPU. Batch at the fork if possible."""
    from scripts.experimental import tt2310_rapid_practice as t, tt1432_long_cut as long
    from . import recovery_clock as clock, body_start, braking_credit as job, late_meeting_drive as replay
    core, = os.sched_getaffinity(0)
    files.update(Path(m.__file__) for m in (t,t.A,long,clock,body_start,job,job.engine,
                                           job.engine.access,replay,checked))
    files.add(long.C.L.F.CPP)
    a,hand,sim,stock,guard = job.engine.access.setup(t,core,np.zeros(3))
    limits = hand.limits[:,:5]

    def advance(early,s,commands):
        assert len(commands)>0 and np.max(abs(commands))<=.8+1.e-10
        state,reason,trace = clock.progress(a,hand,long,guard,early,s,commands)
        return state, reason, np.array(trace)

    def evaluate(state,tapes,heights=(0.,)):
        if len(tapes[0])!=46 or np.max(np.abs(tapes))>.8+1.e-10:
            raise ValueError("invalid tape")
        cut = body_start.restore(state,a,hand,long)
        batch = np.pad(np.asarray(tapes),((0,0),(0,replay.model.HORIZON-46),(0,0)))
        results = [dict(grades=[]) for _ in tapes]
        for mm in heights:
            chosen = t.A.shifted(a,cut,mm/1000.) if mm else cut
            out, q, steps = replay.proof(job,(long,sim,a),chosen,batch)
            for i,result in enumerate(results):
                g = checked.grade({k:out[k][i:i+1] for k in ("approach","exit","legal","landing")},
                                  q[i:i+1],steps[i:i+1])
                result["grades"].append(g)
                if mm==0.:
                    result["q"] = q[i,:steps[i]].tolist()
        return results

    try:
        with t.L.P.S.C.NEAR.local.partner.enabled([]),t.L.P.T.course(a):
            yield limits,advance,evaluate
    finally:
        a.close()
        stock.close()


def pilot():
    sys.setrecursionlimit(6500)
    start = process_time()
    files = {Path(__file__),PLAN,Path(policy.__file__),Path(history.__file__)}
    model = history.model(files)
    rows = []
    with court(files) as (limits,advance,evaluate):
        for meta,early,s,old,p in history.cases(909,files):
            f = np.asarray(meta["f"])
            if not policy.low(f):
                continue
            ready,base = np.array(meta["ref"]),np.array(meta["base"])
            meta.update(initial=p["obs"][meta["start"]][3])
            trials = {}
            for name in ("original","neutral","raised"):
                prep,off,first,side = policy.early(meta["packets"],limits[0],name=="raised")
                prefix = np.vstack([np.array(meta["origin"]),np.zeros_like(prep) if name=="original" else prep])
                state,reason,q = advance(early,s,prefix)
                failed = dict(reason=reason,side=side,first=first,prefix=prefix.tolist(),q=q.tolist())
                if reason:
                    trials[name] = failed
                    continue
                if name=="original":
                    np.testing.assert_allclose(q,[x[2] for x in p["obs"][meta["start"]:meta["cue"]+1]],atol=1.e-7,rtol=0.)
                    rec, = evaluate(state,[base])
                    assert rec["grades"][0]["win"]==old["wins"][0][0]
                    trials[name] = dict(failed,results=[rec])
                else:
                    lead = len(prep)-first if first is not None else 0
                    tapes = [policy.drive(model,f,ready,off,limits,lead,style)
                             for style in ("direct","join")]
                    answers = evaluate(state,tapes,(0.,-1.,1.))
                    trials[name] = dict(failed,results=answers,tapes=np.array(tapes).tolist())
            rows.append(dict(meta=meta,trials=trials))
            print(meta["uid"],meta["j"],[(name,[(sum(g["win"] for g in a["grades"]),a["grades"][0]["hit"])
                  for a in x.get("results",[])]) for name,x in trials.items()],flush=True)
    assert len(rows)==8
    save(ROOT/"practice.json.gz",dict(rows=rows,pins=history.pins(files),cpu=process_time()-start))


if __name__=="__main__":
    pilot()
