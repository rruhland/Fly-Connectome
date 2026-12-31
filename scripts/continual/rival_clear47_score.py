"""Summarize unchanged drives, displaced wins and all modified prefixes."""
import gzip
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import rival_clear47_play as run
from .rival_clear47_play import ROOT, match


def report(rows):
    totals = []
    changed = []
    saved = []
    lost = []
    for row in rows:
        if "results" in row:
            n, index = row["active"], row["index"]
            pair = list(row["results"].values())
            a,b = (np.asarray(v["tape"][:n]) for v in pair)
            assert np.array_equal(a[:row["first"]], b[:row["first"]])
            assert not np.array_equal(a,b)
            assert max(abs(b.ravel()))<=.80000001
            q,r = (np.asarray(v["q"][:n]) for v in pair)
            margins = [v["clearance"] for v in pair]
            assert all(v["samples"]==row["n"]*8+1 and not v["truncated"] for v in margins)
            changed.append(dict(index=index, minimum_mm=[1000*m["minimum"] for m in margins],
                 negatives=[m["negative"] for m in margins], samples=margins[0]["samples"],
                 first=row["first"], peak_rate=float(np.max(abs(a-b))),
                 peak_angle=float(np.max(abs(q-r))),
                 measured_jerk=[float(np.sqrt(np.mean(np.diff(m,3,axis=0)**2))*60**3)
                                for m in (q,r)]))
            y = np.array([[g["win"] for g in v["grades"]] for v in pair], dtype=int)
        else:
            y = np.array([[g["win"] for g in row["grades"]]]*2, dtype=int)
        if y[0,0] and not y[1,0]:
            lost.append(row["index"])
        if y[1,0] and not y[0,0]:
            saved.append(row["index"])
        totals.append(y)
    y = np.array(totals)
    return dict(n=len(y),gains=saved,lost=lost,changed=changed,each=y.sum(0).tolist(),
                stable=y.min(2).sum(0).tolist())


def main():
    t = process_time()
    by = {}
    files = {Path(__file__)}
    cost = 0.
    for panel in ("carry","earlier","next"):
        p = ROOT/f"{panel}.json.gz"
        record = json.loads(gzip.decompress(p.read_bytes()))
        assert match.pins(record["pins"])==record["pins"]
        files.update([p,*map(Path,record["pins"])])
        by[panel] = report(record["rows"])
        cost += record["cpu"]
        print(panel, {k:v for k,v in by[panel].items() if k!="changed"})
    fixed, = [v for v in by["carry"]["changed"] if v["index"]==run.KNOWN]
    ok = fixed["minimum_mm"][0]<0.<fixed["minimum_mm"][1] and all(
            not d["lost"] and d["stable"][0]<=d["stable"][1] and
            all(y>=x for x,y in zip(*d["each"],strict=True)) and
            all(v["negatives"][1]==0 for v in d["changed"]) for d in by.values())
    with (ROOT/"summary.json").open("x") as f:
        json.dump(dict(results=by, useful=ok, cpu=cost+process_time()-t, pins=match.pins(files)),
                  f, allow_nan=False, indent=2)
        f.write("\n")


if __name__=="__main__":
    main()
