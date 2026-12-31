"""CL1973. Endpoint calibration on CL909 and physical counterfactuals on completed starts."""
from pathlib import Path
import sys
from time import process_time
import numpy as np

from . import rival_endpoint as policy, rival_endpoint_train as train, rival_endpoint_capture as capture
from .rival_endpoint_train import PLAN,DESIGN,ROOT,BANK,old,damper
from .rival_reach_transfer import engine,save,history

PILOT = ROOT/"pilot.json.gz"
ORIGINAL=(0.,False,0.,0.)
OPTIONS = [(s,kind,w,d) for s in (0.,.5,1.) for kind,w in
           ((False,0.),(False,.5),(True,.5),(True,1.)) for d in (0.,.05,-.05)]


def model(files):
    files.update((BANK,old.wide.BANK,Path(policy.__file__),Path(policy.front.__file__)))
    with np.load(old.wide.BANK) as orig,np.load(BANK) as spread:
        return policy.Memory(orig,spread)


def historical(panel,files):
    path = damper.PRACTICE if panel==909 else damper.ROOT/"transfer.json.gz"
    files.add(path)
    earlier=history.read(path)
    assert all(history.digest(k)==v for k,v in earlier["pins"].items())
    rows={(r["uid"],r["j"]):r for r in earlier["rows"]}
    for m,source,s,prior,p in history.cases(panel,files):
        key = m["uid"],m["j"]
        if key not in rows:
            continue
        trial=rows.pop(key)["moves"]["hard"]
        if trial["kind"]!="wide":
            continue
        yield (m["i"],m["j"]),source,s,trial,np.array(m["f"])
    assert not rows


def envelope(a):
    g = a["grades"]
    return dict(win=[r["win"] for r in g],hit=[r["hit"] for r in g],
                radius=[r["radius"] for r in g],exit=[r["exit"] for r in g])


def run(panel,options,out,extra=()):
    sys.setrecursionlimit(6800)
    start = process_time()
    files = {Path(__file__),PLAN,DESIGN,Path(old.__file__),Path(damper.__file__),
             Path(train.__file__),Path(history.teach.__file__),Path(history.__file__),Path(engine.__file__),
             old.cameras.ROOT/"camera-909.json.gz",history.phase.SHIFT,history.phase.PRACTICE,*extra}
    reader = model(files)
    rows = []
    with engine.court(files) as (limits,advance,evaluate):
        for key,source,s,trial,f in historical(panel,files):
            cut,reason,trace = advance(source,s,np.asarray(trial["prefix"]))
            assert not reason
            np.testing.assert_array_equal(trace,trial["history"])
            ref=np.array(trial["ref"])
            tapes=np.array([reader.issue(f,ref,limits,o) for o in options])
            np.testing.assert_array_equal(tapes[0],trial["tape"])
            outcomes = evaluate(cut,tapes,(0.,-1.,1.))
            assert outcomes[0]==trial["actual"]
            records=[envelope(a) for a in outcomes]
            rows.append(dict(key=key,f=f.tolist(),ref=ref.tolist(),answers=records))
            print(key,len(rows),sum(t["win"][0] for t in records),round(process_time()-start,2),flush=True)
    save(out,dict(panel=panel,options=options,rows=rows,pins=history.pins(files),cpu=process_time()-start))


if __name__=="__main__":
    run(909,OPTIONS,PILOT)
