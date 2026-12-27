"""CL1697 supplement. Require a full prior event before comparing ordinary losses."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import capture_band_score as score
from .capture_band_score import ROOT, arm, desk

LOCK = "3f85df9fae094ae202c0177ca6f76cca8f3219ef02ee9fbd361335351a33f1ca"


def survivors(bank, cost, mode, first):
    """Select by one earlier measured pattern then R7 loss, without later rows."""
    near = np.flatnonzero(cost <= cost.min()*1.25)
    y = arm.simulate(first["u"][:11, :1], bank[near], mode)
    p = np.floor(y[:, :, 0]+.5).astype(int)
    q = first["q"]
    hit = score.labels(p)[7] == score.labels(q)[7]
    descent = abs(p[8]-p[6]-(q[8]-q[6])) <= 2
    return_ = abs(p[10]-p[8]-(q[10]-q[8])) <= 1
    keep = near[hit & descent & return_]
    return keep[np.argsort(cost[keep], kind="stable")]


def extensions(rows, bank, mode):
    extension = []
    for r in rows:
        u = np.pad(r["u"][:, :1], ((0, 90), (0, 0)), mode="edge")
        q = arm.simulate(u, bank, mode)[:, :, 0]
        travel = abs(np.diff(q, axis=0))
        extension.append(dict(id=r["id"], first=travel[-90:-75].sum(axis=0),
                              last=travel[-15:].sum(axis=0)))
    return extension


def shift_delay(u, later, p, mode):
    shifted = {}
    for shift in (-.15, .15):
        test = p.copy()
        test[0, 0] += shift
        if arm.LOW[0] <= test[0, 0] <= arm.HIGH[0]:
            y = arm.simulate(u, test, mode)[:, 0]
            shifted[str(shift)] = score.assess(later[1:], y[:, 1:])
    return shifted


def perturb(r, p, mode):
    points = []
    for i in range(8):
        for delta in (-1, 1):
            u = r["u"][:, :1].copy()
            u[i, 0] += delta
            y = arm.simulate(u, p, mode)[:, 0]
            v = np.diff(np.floor(y[6:11, 0]+.5).astype(int))
            points.append(dict(read=i, delta=delta, steps=v, turn=(v[1] <= -2)
                               and (v[2] >= 2)))
    return points


def main():
    start = process_time()
    inputs = (ROOT/"results.json.gz", ROOT/"TRANSFER.md", Path(__file__), Path(score.__file__),
              Path(desk.__file__), Path(arm.__file__))
    pins = {str(p.resolve().relative_to(Path.cwd())):sha256(p.read_bytes()).hexdigest() for p in inputs}
    assert pins[str(ROOT/"TRANSFER.md")] == LOCK
    raw = desk.recorded()
    pins[desk.SOURCE] = sha256(raw.encode()).hexdigest()
    primary = json.loads(gzip.decompress(inputs[0].read_bytes()))
    assert all(pins[k] == v for k, v in primary["pins"].items() if k in pins)
    rows = list(score.samples(raw))
    later = rows[10:]
    u = score.pack(later)[0]
    result = dict(pins=pins, models={})
    for mode in ("capture", "fixed"):
        bank, cost = arm.search(*score.pack(rows[:10]), mode)
        ids = survivors(bank, cost, mode, later[0])
        expected = primary["models"][mode]["support"]["strong_51/8"]["near"]["n"]
        assert len(ids) == expected
        ix = ids[0]
        p = bank[ix:ix+1]
        y = arm.simulate(u, bank[ids], mode)
        erased = p.copy()
        erased[:, arm.NAMES.index("restitution")] = 0.
        comparison = score.grade(later, arm.simulate(u, erased, mode)[:, 0])
        sets = []
        tails = extensions(rows, bank[ids], mode)
        for i, j in enumerate(ids):
            log = score.assess(later[1:], y[:, i, 1:])
            sets.append(dict(index=j, p=bank[j], cost=cost[j], hits=log["hits"], strong=log["strong"],
                             false=log["false"], false_held=log["false_held"],
                             cycles=[t["id"] for t in tails if t["last"][i] >= .5]))
        result["models"][mode] = dict(selected=sets[0], cohort=sets, tails=tails,
                                     score=score.grade(later, y[:, 0]), y=y[:, 0], erase=comparison,
                                     shifted=shift_delay(u, later, p, mode),
                                     changed=perturb(later[1], p, mode))
    result["cpu"] = process_time()-start
    with (ROOT/"transfer.json.gz").open("xb") as f:
        content = json.dumps(result, default=lambda x:x.tolist(), allow_nan=False).encode()
        f.write(gzip.compress(content, mtime=0))
    print(result["cpu"])


if __name__ == "__main__":
    main()
