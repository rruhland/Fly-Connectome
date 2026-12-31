"""CL1973. Separate comparisons on historical and new altered game histories."""
from pathlib import Path
from time import process_time
import sys
import numpy as np

from . import rival_endpoint_native as study
from .rival_endpoint_native import ROOT,history,engine,save,capture,old,train
from . import timing_motion

TRANSFER=ROOT/"TRANSFER.md"
OUT=ROOT/"transfer.json.gz"
OPTION=(1.,False,0.,-.05)
PAIR=(study.ORIGINAL,OPTION)


def observed(files):
    for source,s,p,t,meta,h in capture.cases(files):
        if meta["trial"].get("branch")!="wide":
            continue
        j=meta["j"]
        f=np.array(meta["r"]["choice"]["f"])
        trial=dict(ref=h["ref"],truth=p["placements"]["delivered"][j],
                   t=t,n=meta["r"].get("recovery",t+meta["offset"]+46)-meta["offset"]-t,p=p)
        yield (meta["i"],j),source,s,trial,f


def motion(records):
    groups = [[],[]]
    for row in records:
        n = min(47,*(len(x["q"]) for x in row["physical"]))
        for batch,u,r in zip(groups,row["commands"],row["physical"],strict=True):
            batch.append(dict(points=[dict(obs=[[None,None,q] for q in r["q"][:n]],actions=u[:n-1])]))
    return [timing_motion.motion(group) for group in groups]


def study_rows(panel,iterator,advance,evaluate,limits,reader):
    rows=[]
    for key,source,s,trial,f in iterator:
        ref = np.array(trial["ref"])
        if panel==914:
            s,reason,trace=advance(source,s,np.array(trial["prefix"]))
            assert not reason
            np.testing.assert_array_equal(trace,trial["history"])
        else:
            np.testing.assert_allclose(ref,s["ref"][:5],atol=1.e-8,rtol=0.)
        u=np.array([reader.issue(f,ref,limits,option) for option in PAIR])
        physical=evaluate(s,u,(0.,-1.,1.))
        if panel==914:
            assert physical[0]==trial["actual"]
        else:
            t,p,n=trial["t"],trial["p"],min(46,trial["n"])
            assert n>5
            np.testing.assert_array_equal(u[0,:n],np.asarray(p["actions"][t:t+n])[:,:5])
            truth = trial["truth"]
            mark = physical[0]["grades"][0]
            assert bool(truth["near_landed"])==mark["win"]
            assert bool(truth["near_contact"])==mark["hit"]
            upto = min(n,len(physical[0]["q"]))
            np.testing.assert_allclose(physical[0]["q"][:upto],[v[2] for v in p["obs"][t:t+upto]],
                                       rtol=0.,atol=1.e-7)
        code=reader.old.code(f)
        rows.append(dict(key=key,f=f.tolist(),ref=ref.tolist(),physical=physical,commands=u.tolist(),
                         code=code.tolist(),adjusted=reader.read(f,ref,*OPTION).tolist()))
    assert len(rows)==(21 if panel==914 else 29)
    report=dict(rows=rows,motion=motion(rows))
    y=np.array([[[z["win"] for z in x["grades"]] for x in row["physical"]] for row in rows])
    print(panel,y.sum(0),y.all(2).sum(0),flush=True)
    return report


def run():
    sys.setrecursionlimit(7000)
    start=process_time()
    pilot=history.read(study.PILOT)
    assert all(history.digest(p)==h for p,h in pilot["pins"].items())
    files = {Path(__file__),Path(capture.__file__),Path(capture.cap.__file__),Path(timing_motion.__file__),
             Path(timing_motion.prior.__file__),TRANSFER,study.PILOT}
    reader=study.model(files)
    with engine.court(files) as (limits,advance,evaluate):
        args=(advance,evaluate,limits,reader)
        a=study_rows(914,study.historical(914,files),*args)
        b=study_rows(1970,observed(files),*args)
    save(OUT,dict(earlier=a,recent=b,options=PAIR,cpu=process_time()-start,pins=history.pins(files)))


if __name__=="__main__":
    run()
