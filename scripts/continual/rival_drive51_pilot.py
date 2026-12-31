"""CL2051. Native action opportunities only. No use of hidden variables during play."""
from pathlib import Path
from time import process_time
import sys
import gzip
import json

import numpy as np

from . import rival_drive51 as movement, rival_clear47 as support
from .rival_clear47_play import reference, pilot, latent, match

ROOT = Path("artifacts/cl2051_rival_drive")
PLAN = ROOT / "PROTOCOL.md"


def materials(files):
    files.update([Path(__file__), PLAN, *[Path(m.__file__) for m in (movement, support, pilot,
                          latent, reference, reference.guarded, reference.guarded.hold, match)]])


def action(court,body,case,params,change):
    _,p,t,m = case
    f,ref,z,_ = params
    original = latent.issue(np.zeros(11),z,ref,f,court.limits)
    u = movement.drive(original,z,f,change)
    return pilot.Task(body,court.limits,p["obs"][t-1][2],"rim",u,46,support.Support)


def examine(court,body,case,params,fields):
    cut,p,t,m = case
    a = {"original":reference.actor(court,body,case,params,np.zeros(11))}
    a.update({k:action(court,body,case,params,v) for k,v in enumerate(fields)})
    y = court.run(cut,a,(0.,))
    stock = y.pop("original")
    assert reference.check(stock,case)
    assert stock["grades"][0]["win"] == y[0]["grades"][0]["win"]
    return y


def run(panel, all_rows):
    t = process_time()
    files = set()
    materials(files)
    path = reference.ROOT/f"fit-{panel}.json.gz"
    old = json.loads(gzip.decompress(path.read_bytes()))
    assert match.pins(old["pins"])==old["pins"]
    files.add(path)
    data = {tuple(r["index"]):r for r in old["rows"]}
    fields = movement.proposed()
    rows = []
    with match.native(files) as court:
        for case,body,params in reference.inputs(panel,files):
            cut,p,t0,m = case
            index = reference.index(m)
            ref = data.pop(tuple(index))
            if ref["native"] != all_rows:
                continue
            y = examine(court,body,case,params,fields)
            grades = [v["grades"][0] for v in y.values()]
            previous = sum(g["win"] for g in ref["grades"])
            assert grades[0]["win"]==all_rows
            print(panel,index,previous,sum(g["win"] for g in grades),round(process_time()-t,1),
                  flush=True)
            rows.append(dict(index=index, f=ref["f"],z=ref["z"],q=ref["q"],dq=ref["dq"],
                             ref=ref["ref"],earlier=previous,grades=grades))
        assert not data
        label = "wins" if all_rows else "loss"
        match.store(ROOT/f"{label}-{panel}.json.gz",files,rows=rows,fields=fields.tolist(),
                    checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(8200)
    run(sys.argv[1], bool(int(sys.argv[2])))
