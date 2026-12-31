"""CL1966. Pair wider frontal strokes with the same real motion through the cue."""
from pathlib import Path
from time import process_time
import sys

import numpy as np

from . import rival_reach_native as native, rival_reach_wide as wide
from .rival_reach_native import ROOT,history,save,engine,motor,AT

WIDER = ROOT/"practice_front.json.gz"


def extra():
    sys.setrecursionlimit(7000)
    start=process_time()
    first=history.read(native.TRAIN)
    assert all(history.digest(k)==v for k,v in first["pins"].items())
    model=wide.model()
    files = {Path(__file__),Path(wide.__file__),native.TRAIN,wide.EXTEND,wide.BANK}
    rows=[]
    with engine.court(files) as (limits,advance,evaluate):
        seen=history.cases(909,files)
        for t,(meta,source,s,original,p) in zip(first["rows"],seen,strict=True):
            assert (meta["uid"],meta["j"])==(t["uid"],t["j"])
            if t["reason"] or t["front"]:
                continue
            ref,f = np.array(t["ref"]),np.array(meta["f"])
            if not wide.wider(ref,f):
                continue
            state,reason,trace = advance(source,s,np.asarray(t["prefix"]))
            assert not reason
            np.testing.assert_array_equal(trace,t["history"])
            code = model.code(f)
            actions = [wide.approach(code,ref,limits,lag) for lag in (.5,1.,1.5)]
            results = evaluate(state,actions,(0.,-1.,1.))
            rows.append(dict(i=t["i"],j=t["j"],uid=t["uid"],code=code.tolist(),results=results,
                             f=f.tolist(),nominal=t["nominal"],earlier=[g["win"] for g in t["urgent"]["grades"]]))
    save(WIDER,dict(rows=rows,pins=history.pins(files),cpu=process_time()-start))
    print(len(rows),"earlier",np.sum([x["earlier"] for x in rows],axis=0),"original",
          np.sum([x["nominal"] for x in rows],axis=0))
    for j in range(3):
        wins = np.array([[z["win"] for z in x["results"][j]["grades"]] for x in rows])
        print(j,wins.sum(axis=0),wins.all(1).sum(),sum(x["results"][j]["grades"][0]["hit"] for x in rows))


if __name__=="__main__":
    extra()
