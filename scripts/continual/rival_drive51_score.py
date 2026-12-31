"""Separate a search opportunity from what a learner can actually use."""
from pathlib import Path
from time import process_time
import json
import gzip

import numpy as np
from . import rival_drive51_pilot as study
from .rival_drive51_pilot import match, ROOT, movement


def describe(panel,r):
    grades=r["grades"]
    assert len(grades)==83 and not grades[0]["win"]
    wins=[i for i,g in enumerate(grades) if g["win"]]
    hits=[g for g in grades if g["hit"]]
    return dict(panel=panel,index=r["index"],prior=r["earlier"],n=len(wins),wins=wins,hits=len(hits),
                phase=60*grades[0]["approach"][0]-r["z"][10],
                peak_forward=max((g["exit"][3] for g in hits),default=None))


def compare(rows):
    prior=[r for r in rows if r["prior"]]
    absent=[r for r in rows if not r["prior"]]
    new=sum(bool(r["n"]) for r in absent)
    return dict(cases=len(rows),opportunities=sum(bool(r["n"]) for r in rows),
                prior=len(prior),uncovered=len(absent),new=new,
                lost=sum(not r["n"] for r in prior),changes=82*len(rows),advance=new>=3)


def main():
    rows=[]
    files={Path(__file__),Path(study.__file__)}
    t=process_time()
    cpu=0.
    for panel in ("earlier","next"):
        path=ROOT/f"loss-{panel}.json.gz"
        files.add(path)
        d=json.loads(gzip.decompress(path.read_bytes()))
        assert match.pins(d["pins"])==d["pins"]
        np.testing.assert_array_equal(d["fields"],movement.proposed())
        assert d["checks"]==84*len(d["rows"])
        rows.extend(describe(panel,r) for r in d["rows"])
        cpu+=d["cpu"]
    stats=compare(rows)
    assert stats["cases"]==14 and stats["uncovered"]==8
    out=dict(rows=rows,**stats,cpu=cpu+process_time()-t,pins=match.pins(files))
    with (ROOT/"summary.json").open("x") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")
    print(stats,out["cpu"])


if __name__=="__main__":
    main()
