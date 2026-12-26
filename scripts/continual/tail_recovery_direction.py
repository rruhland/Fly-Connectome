"""CL1482. Identify which relaxed conditions admit a pitch request."""
from time import process_time
from pathlib import Path
import gzip
import json
import sys

import numpy as np
from scipy.spatial import cKDTree

from .tail_recovery_score import examples, ROOT, run, scale, ROLES


def contrast(donors, queries):
    x = donors[donors[:, :9].any(1), :9]
    y = queries[:, :9]

    def match(x, y):
        return cKDTree(x).query(y, p=np.inf, workers=1)[0] <= 2

    axis = [match(x[:, i::3], y[:, i::3]) for i in range(3)]
    time = [match(x[:, i:i+3], y[:, i:i+3]) for i in range(0, 9, 3)]
    return dict(n=len(y), exact=int(match(x,y).sum()),
                unsigned=int(match(abs(x),abs(y)).sum()),
                axes=[int(m.sum()) for m in axis],
                independent_axis=int(np.all(axis, axis=0).sum()),
                independent_time=int(np.all(time, axis=0).sum()),
                first=int(time[0].sum()))


def score():
    start = process_time()
    data = json.loads(gzip.decompress((ROOT/"traces.json.gz").read_bytes()))
    main = json.loads((ROOT/"results.json").read_text())
    _, bank = zip(*examples(data), strict=True)
    scores = {}
    for panel, name in [("cl1420", "original"), ("cl1434", "livelier")]:
        offers = []
        for j in range(4):
            p = Path(f"artifacts/cl1442_renew_motion/{panel}/vision/local/part-{j}.json.gz")
            assert run.digest(p) == main["pins"][str(p)]
            offers.extend(json.loads(gzip.decompress(p.read_bytes())))
        groups = [x for _,x in scale.bounce(offers)]
        assert len(groups)==32 and all(len(g["active"]) and np.isnan(g["active"][0,-1]) for g in groups)
        scores[name] = {}
        for role in ROLES:
            donors = np.vstack([b[role] for b in bank])
            c = {k:contrast(donors,np.vstack([x[k] for x in groups])) for k in ("opening","reversal")}
            c["activation"] = contrast(donors,np.vstack([x["active"][:1] for x in groups]))
            for k in ("opening","reversal"):
                assert c[k]["exact"] == main["coverage"][role][name]["summary"][k]["request"]
            scores[name][role] = c
    pins = {str(f.resolve().relative_to(Path.cwd())):run.digest(f) for f in (
        Path(__file__), ROOT/"FOLLOWUP.md", ROOT/"results.json",ROOT/"traces.json.gz")}
    return dict(pins=pins, scores=scores, cpu=process_time()-start)


if __name__ == "__main__":
    path = ROOT/"direction.json"
    out = score()
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            json.dump(out,f, allow_nan=False)
            f.write("\n")
    else:
        assert out == dict(json.loads(path.read_text()), cpu=out["cpu"])
    print(out)
