"""CL1885. Evaluator-only, synchronized rate envelope under original target limits."""
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import short_lift as base

GRID = tuple(product((1,-1),range(6),range(1,8),range(7)))
LOCK = "39ed6a7ab1076a3593a1eefa5b763a90f7eca37bc163bf09f38d898c82b4e3dc"


def rates(n):
    signs, a,b,c = np.asarray(GRID).T[:,:,None]
    j = np.arange(n)[None]
    y = 8*signs*np.where(j<a,1,np.where(j<a+b,-1,np.where(j<a+b+c,1,-1)))
    return np.repeat(y[:,:,None],3,axis=2)


def options(e, library):
    tape = e["tape"]
    start,stop = e["r"]["start"],e["stop"]
    rows, indices = [tape[None]], {}
    for name,cut in zip(base.CUTS,base.cues(e),strict=True):
        if cut is None:
            indices[name] = None
            continue
        indices[name] = (len(rows)-1)*len(GRID)+1
        commands = np.repeat(tape[None],len(GRID),axis=0)
        commands[:,cut:stop,1:4] = base.project(rates(stop-cut),e["x"][cut-start:],e["origin"],
                                               tape[cut-2,1:4],tape[cut-1,1:4])
        commands[:,stop:,1:4] = commands[:,stop-1:stop,1:4]
        rows.append(commands)
    return np.concatenate(rows),indices,len(GRID)


def main():
    from . import short_flight_score as source
    plan = base.ROOT/"EXTREMES.md"
    assert sha256(plan.read_bytes()).hexdigest()==LOCK
    pair = source.pair
    files = [plan,base.ROOT/"results.json.gz",source.RESULT,Path(__file__),Path(base.__file__),Path(source.__file__)]
    old = pair.read(files[1])
    roster = pair.read(source.RESULT)
    rows = []
    with pair.runtime() as (_,sim), patch.object(base,"options",options):
        for r,d in zip(old["rows"],roster["rows"],strict=True):
            assert r["seed"]==d["seed"]
            assert r["online"]["n"]==d["online"]["n"] and r["fixed"]["n"]==d["fixed"]["n"]
            row = dict(seed=r["seed"])
            rows.append(row)
            if "batches" not in r:
                continue
            p = np.asarray(d["params"])
            i = r["i"]
            path = source.study.path(i,"online")
            files.append(path)
            film, = pair.read(path)
            with source.study.config(i,"online"):
                e = pair.example(i,film,p,"active")
            checked = base.reference(e,film,p,sim,pair,source.old)
            np.testing.assert_allclose(checked["hits"],r["online"]["hits"],atol=1.e-7,rtol=0.)
            row["batches"] = base.experiment(e,p,[],pair,sim)
            print(i,round(pair.cpu(),2),[None if not b else len(b["witnesses"]) for b in row["batches"].values()],
                  flush=True)
    source.sessions.base.write(base.ROOT/"extremes.json.gz",dict(rows=rows,grid=GRID,
                              cpu=pair.cpu(),pins=source.films.src.pins(files)))


if __name__=="__main__":
    main()
