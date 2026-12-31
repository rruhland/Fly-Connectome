"""CL2037. Restore the original actuator or suppress the tilt input separately."""
from contextlib import nullcontext
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

import numpy as np

from . import desk_transfer37 as trial
from .desk_transfer37 import delivery,live,c,prior,judge,ROOT,SEED

OUT=ROOT/"crossed.json.gz"
MODES=("receipt","blind","desk","desk_blind")


def pair(i,name):
    _,group,params,law=trial.body(i)
    if name.startswith("desk"):
        params=delivery.worlds.earlier.make(np.random.default_rng(SEED+i),group,trial.M)
        law=None
    if name not in MODES:
        raise ValueError(name)
    archive=delivery.read(trial.path(i,"proxy"))
    assert np.array_equal(np.delete(params,106,1),np.delete(np.asarray(archive["params"]),106,1))
    old=live.prior.player("curve")
    records=[]
    for j,p in enumerate(params):
        hide=patch.object(live.active.Session,"initial",lambda _,obs:live.active.angle.MISSING)
        switch=(patch.object(delivery,"Apparatus",lambda law:c) if law is None else nullcontext())
        with switch,(hide if name.endswith("blind") else nullcontext()):
            row,reading=trial.play(p,law,i,j,"proxy",old.weights(),old.estimate().values(),np.zeros(3))
        if name=="receipt":
            prior_index=archive["histories"]["prior"][j]["row"]
            assert archive["rows"][prior_index]["command"]==row["command"]
        for k in ("log","observed_pitch","marks"):
            row.pop(k)
        old.update(reading)
        records.append(row)
    return records


def main():
    import cv2
    cv2.setNumThreads(1)
    t=process_time()
    files=trial.sources()|{Path(__file__),ROOT/"ATTRIBUTION.md"}
    files.update(trial.path(i,"proxy") for i in range(trial.N))
    results={}
    for key in MODES:
        results[key]=[pair(i,key) for i in range(trial.N)]
        print(key,[(sum(r[k] for a in results[key] for r in a),sum(r[k]>=2 for a in results[key]
               for r in a)) for k in ("both","power")],round(process_time()-t,2),flush=True)
    delivery.store(OUT,dict(cpu=process_time()-t,results=results,pins=delivery.pins(files)))


if __name__=="__main__":
    main()
