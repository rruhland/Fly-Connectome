"""Comparison of frozen motor alternatives on matched projected practice draws."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import first_rise142_direct as direct, stop_margin137_screen as previous
from .first_rise142_direct import ROOT, delivery, train, lab

SCREEN = ROOT/"screen.json"
PLAN = ROOT/"TRANSFER.md"
ARCHIVE = ROOT/"practice.npz"
ROLES = ("carry", "reset", "frozen", "no_hidden", "old", "old_carry", "direct", "direct_reset",
         "turn", "old_turn", "direct_turn")
SEED = 2142640
BATCH = 24


def models(files):
    a,b = set(),set()
    (main,old),_ = train.read(a)
    other,_ = direct.read(b)
    files.update(a | b | {PLAN, Path(__file__), Path(previous.__file__)})
    return main,old,other


def recipe(key, weights):
    if key not in ROLES:
        raise ValueError("unknown player")
    w = weights[1] if key.startswith("old") else weights[2] if key.startswith("direct") else weights[0]
    if key=="no_hidden":
        w = np.r_[w[:48],np.zeros(len(w)-48)]
    mode = "reset" if key.endswith("reset") else "frozen" if key in ("frozen","old","old_turn") else "carry"
    return w,mode


def summarize(r):
    return dict(train.quality(r),first=int(((r[...,24]>.05)&(r[...,25]>=.045)).sum()),
                heights=[[int((r[...,j]>=k).sum()) for k in (1,2,3,4,8)] for j in (2,3)])


def evaluate(data):
    return dict(stats={k:summarize(r) for k,r in data.items()},
                vs={k:previous.compare(data["carry"],r) for k,r in data.items()})


def run():
    t = process_time()
    files = set()
    players = models(files)
    probe = train.draw(SEED-1,8,2,True,0.)
    checks = [train.verify(probe, players[:2], "carry"),direct.verify(probe, [players[2]], "carry")]
    recordings,coupled = [],[]
    for i in range(BATCH):
        field = train.draw(SEED+i,16,6,True,0.)
        coupled.append(field.config[:,0]==1.)
        rows = []
        for k in ROLES:
            w,mode = recipe(k,players)
            f = direct.run if k.startswith("direct") else train.run
            field.lens[...,5] = lab.STEPS+1 if k.endswith("turn") else 0.
            rows.append(f(field,w,mode)[0])
        np.testing.assert_array_equal(rows[0][:,0],rows[1][:,0])
        np.testing.assert_array_equal(rows[6][:,0],rows[7][:,0])
        recordings.append(rows)
    stack = np.concatenate(recordings,axis=1)
    arms = np.concatenate(coupled)
    data = dict(zip(ROLES,stack,strict=True))
    report = {k:evaluate({key:a[ix] for key,a in data.items()}) for k,ix in
              (("all",slice(None)),("coupled",arms),("signed",~arms))}
    if ARCHIVE.exists():
        with np.load(ARCHIVE,allow_pickle=False) as f:
            np.testing.assert_array_equal(f["rows"],stack)
            np.testing.assert_array_equal(f["coupled"],arms)
    else:
        np.savez_compressed(ARCHIVE, rows=stack, coupled=arms)
    pilots = {}
    for k,module in (("residual",train),("direct",direct)):
        with np.load(module.FIT,allow_pickle=False) as f:
            pilots[k] = dict(updates=len(f["history"]),chosen=module.SCHEDULE[int(f["selected"])],
                             stats=[summarize(x) for x in f["validation"]])
    doc = dict(checks=checks,pilots=pilots,results=report,cpu=process_time()-t,pins=delivery.pins(files|{ARCHIVE}))
    for k,s in report["all"]["stats"].items():
        print(k,s["count"],s["moving"],round(s["held"],2),flush=True)
    if SCREEN.exists():
        old = json.loads(SCREEN.read_bytes())
        old["cpu"] = doc["cpu"]
        assert old==doc
    else:
        SCREEN.write_text(json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    run()
