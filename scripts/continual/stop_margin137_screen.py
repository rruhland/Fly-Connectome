"""Disjoint validation, later practice and controls before the measured clock."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import stop_margin137_bounded as train
from .stop_margin137_bounded import ROOT, FIT, motor, delivery, quality

ROLES = ("carry", "reset", "frozen", "unmeasured", "step", "old")
BATCH = 24
SCREEN = ROOT/"screen.json"
ARCHIVE = ROOT/"practice.npz"
SEED = 2137700


def recipe(k, models):
    a, b, old = models
    if k not in ROLES:
        raise ValueError("unknown ablation")
    w = a
    if k == "step":
        w = b
    if k == "old":
        w = old
    if k == "unmeasured":
        w = np.r_[a[:48], motor.remove_feedback(a[48:])]
    return w, k if k in ("reset", "frozen") else "carry"


def compare(x, y):
    def summarize(k):
        d = 1*(x[...,1]>=k)-1*(y[...,1]>=k)
        return dict(gain=int((d>0).sum()), loss=int((d<0).sum()), first=int(d[:,0].sum()),
                    later=int(d[:,1:].sum()), omit=int(d.sum()-d.sum(1).max()))
    return {str(k): summarize(k) for k in (1,2,3,4,8)}


def examine(rows):
    return dict(stats={k:quality(x) for k, x in zip(ROLES, rows, strict=True)},
                vs={k:compare(rows[0],x) for k,x in zip(ROLES, rows, strict=True)})


def run():
    t = process_time()
    files = set()
    models, _ = train.read(files)
    files.add(Path(__file__))
    n = train.verify(train.draw(SEED-1,8,2,True), models, "carry")
    stacks, coupled = [], []
    for i in range(BATCH):
        field = train.draw(SEED+i, 16, 6, True)
        coupled.append(field.config[:,0] == 1.)
        rows = []
        for key in ROLES:
            w, mode = recipe(key, models)
            rows.append(train.run(field, w, mode)[0])
        np.testing.assert_array_equal(rows[0][:,0], rows[1][:,0])
        for r in rows:
            np.testing.assert_array_equal(rows[0][...,13],r[...,13])
        stacks.append(np.stack(rows))
    rows = np.concatenate(stacks, axis=1)
    arms = np.concatenate(coupled)
    report = {"all":examine(rows), "coupled":examine(rows[:,arms]), "signed":examine(rows[:,~arms])}
    with np.load(FIT, allow_pickle=False) as fit:
        pilots = [quality(v) for v in fit["validation"]]
        summary = dict(steps=len(fit["history"]), chosen=fit["chosen"].tolist(),
                       passing=fit["flags"].tolist(), pilots=pilots)
    if ARCHIVE.exists():
        with np.load(ARCHIVE, allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"], rows)
            np.testing.assert_array_equal(f["coupled"], arms)
    else:
        np.savez_compressed(ARCHIVE, rows=rows, coupled=arms)
    for key,v in report["all"]["stats"].items():
        print(key, v["count"], v["total"], np.round(np.array(v["motion"])[[3,5,9,10,13]], 2), flush=True)
    doc = dict(practice=report, selection=summary, verified=n,
               pins=delivery.pins(files | {ARCHIVE}), cpu=process_time()-t)
    if SCREEN.exists():
        old = json.loads(SCREEN.read_bytes())
        old["cpu"] = doc["cpu"]
        assert old == doc
    else:
        SCREEN.write_text(json.dumps(doc, sort_keys=True, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
