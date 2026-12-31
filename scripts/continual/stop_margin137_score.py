"""Reconstruct every receipt, the subsequent feedback, holds and powered contacts."""
from collections import Counter
from pathlib import Path
from time import process_time
from unittest.mock import patch
import gzip
import json
import sys

import numpy as np

from . import stop_margin137_panel as panel
from . import clock_power132_verify as verifier, clock_power132_score as score
from . import clock_power132_risk as risk
from .stop_margin137_panel import ROOT, ROLES, STRESS, screen, train, delivery
from .clock_power132_verify import shadow, TICK, reader

Parent, bound = verifier.controller(train.PROFILE)


class Independent(Parent):
    """Scalar arithmetic against the public player. No feedback from the grade."""
    def _command(self, obs, ref, q, dq, cue):
        base = super()._command(obs,ref,q,dq,cue)
        step = [round(v/TICK) for v in base[1:4]]
        difference = [r+x-y for r,x,y in zip(ref,step,q,strict=True)]
        intensity = min(sum(z*z for z in difference)/1024., 1.5)
        g = (difference[0]+difference[1]+difference[2])/3.
        v = (dq[0]+dq[1]+dq[2])/3.
        changed = [0.]
        for k, x in enumerate(step):
            values = [difference[k]/24., dq[k]/9., x/12., self.rate[k]/12.,
                      g/24., v/9., intensity*difference[k]/24., intensity*g/24.]
            correction = 0.
            for weight, value in zip(self.coeff[8*k:8*k+8],values,strict=True):
                correction += weight*value
            y = bound(x+max(-4., min(correction,4.)),ref[k],self.rate[k])
            changed.append(y*TICK)
        self.moved += int(changed[1:] != list(base[1:4]))
        return (*changed,0.)


def reissue(key, models, before, entry, row, attempt):
    assert entry["before"]==before
    w,mode = screen.recipe(key,models)
    actor = Independent(dict(verifier.frozen(),face=w[:48].tolist()),
                        shadow.Memory(face=tuple(before)),"face_only")
    actor.coeff = w[48:].tolist()
    actor.drive.memory.mode = mode
    actor.moved = 0
    exchanges = row["record"]["exchanges"]
    with patch.object(shadow.base,"_bound",bound):
        for n,step in enumerate(attempt.steps):
            obs, receipt = step.observation,step.receipt
            idle = bool(receipt and exchanges[n].get("idle_gap",False))
            request = actor.predict(shadow.public(obs), idle_gap=idle)
            if receipt is None:
                assert request.ended and request.reason=="expired" and not any(request.change)
                continue
            assert request.enabled==obs.active and not request.ended
            assert tuple(a+b for a,b in zip(obs.ref,request.change,strict=True))==receipt.issued
            actor.accept(receipt)
    assert entry["cue"]==actor.trigger and entry["errors"]==actor.drive.errors
    after = actor.drive.memory.save() if attempt.eligible and mode=="carry" else before
    assert after==entry["after"]
    return after,actor.moved


def read(name,i,files,stress=True):
    path = panel.path(name,i)
    files.add(path)
    if name not in ("novel","blink"):
        files.add(panel.earlier.path(name,i))
    blob = json.load(gzip.open(path))
    models,_,pins = panel.materials()
    assert blob["name"]==name and blob["i"]==i and blob["pins"]==pins
    p,_,cfg = panel.room(name,i)
    rows = {k:[] for k in ROLES}
    histories = {k:[0.]*9+[0] for k in ROLES}
    branches = {k:[] for k in STRESS}
    counters = Counter()
    for j,case in enumerate(blob["trials"]):
        cache, stress_cache = {},{}
        for k in ROLES:
            entry = case["roles"][k]
            assert case["roles"]["carry"]["cue"]==entry["cue"]
            idx = entry["index"]
            row = case["paths"][idx]
            if idx not in cache:
                attempt = reader.parse(row["record"])
                cache[idx] = (attempt,verifier.recover(p[j],cfg[j],j,row,attempt))
                counters["paths"] += 1
            attempt,measure = cache[idx]
            before = histories[k]
            histories[k],changed = reissue(k, models, before, entry, row, attempt)
            counters["reads"] += len(attempt.steps)
            if measure["receipts"]:
                v = np.diff(measure["receipts"],axis=0,prepend=np.zeros((1,3)))
                assert np.max(abs(v))<=train.PROFILE[0]
                assert np.max(abs(np.diff(v,axis=0,prepend=np.zeros((1,3)))))<=train.PROFILE[1]
            rows[k].append(dict(i=i,j=j,idx=idx,changed=changed, updated=histories[k]!=before,**measure,
                                **{a:b for a,b in row.items() if a!="record"}))
            if stress and k in STRESS:
                if idx not in stress_cache:
                    stress_cache[idx] = risk.receipts(p[j],cfg[j],row)
                arr = stress_cache[idx]
                counters["holds"] += len(arr)
                assert len(arr)==measure["active_reads"]
                branches[k].append(arr)
        if not j:
            assert rows["carry"][-1]["idx"]==rows["reset"][-1]["idx"]
    return rows, branches, counters, blob["cpu"]


def stress_comparison(a,b):
    assert len(a)==len(b)
    diffs = np.array([x[:,4:].max(0)-y[:,4:].max(0)
                      for x,y in zip(a,b,strict=True) if len(x) and len(y)])
    return dict(n=len(diffs), improved=(diffs<-1.e-6).sum(0).tolist(),
                worse=(diffs>1.e-6).sum(0).tolist(), mean=diffs.mean(0).tolist(),
                median=np.median(diffs,axis=0).tolist(),quantiles=np.quantile(diffs,[.1,.9],axis=0).tolist())


def evaluate(name):
    t = process_time()
    files = {Path(__file__),Path(verifier.__file__),Path(score.__file__),Path(risk.__file__),
             Path(shadow.__file__),Path(verifier.build.__file__),verifier.build.ACQUIRED,
             verifier.build.PRIOR,Path(score.align.__code__.co_filename)}
    costs = Counter()
    rows = {k:[] for k in ROLES}
    branches = {k:[] for k in STRESS}
    cpu = 0.
    for i in range(panel.PANELS[name]):
        data, holds, checks, gen = read(name,i,files)
        costs.update(checks)
        cpu += gen
        for k in ROLES:
            rows[k].extend(data[k])
        for k in STRESS:
            branches[k].extend(holds[k])
        print(name,i,round(process_time()-t,2),costs["reads"],costs["holds"],flush=True)
    stats = {k:dict(score.summary(v),modified=sum(r["changed"] for r in v)) for k,v in rows.items()}
    if name not in ("novel","blink"):
        path = panel.earlier.ROOT/(name+".json")
        prior = json.loads(path.read_bytes())["stats"]["trained_middle"]
        files.add(path)
        assert prior=={k:v for k,v in stats["old"].items() if k!="modified"}
    contrasts = {k:score.relative(rows["carry"],v) for k,v in rows.items() if k!="carry"}
    assert contrasts["reset"]["early"]==0
    stress = {k:risk.report([x for x in v if len(x)]) for k,v in branches.items()}
    delta = {k:stress_comparison(branches["carry"],v) for k,v in branches.items() if k!="carry"}
    for k,s in stats.items():
        q = stress[k]["worst"]["first"] if k in STRESS else []
        print(name,k,s["all"]["count"],s["motion"]["abrupt"],np.round(q,1),flush=True)
    series = dict(labels=risk.HEADER, branches={k:[v.tolist() for v in a] for k,a in branches.items()})
    path = ROOT/f"{name}-holds.json.gz"
    payload = json.dumps(series, separators=(",",":"), sort_keys=True, allow_nan=False).encode()
    if path.exists():
        assert gzip.decompress(path.read_bytes())==payload
    else:
        path.write_bytes(gzip.compress(payload,compresslevel=4,mtime=0))
    files.add(path)
    doc = dict(generation=cpu, stats=stats, contrasts=contrasts, stress=stress, difference=delta,
             checks=costs, pins=delivery.pins(files), cpu=process_time()-t)
    output = ROOT/f"{name}.json"
    text = json.dumps(doc, sort_keys=True, indent=2, allow_nan=False, default=lambda x:x.item())+"\n"
    if output.exists():
        old = json.loads(output.read_bytes())
        old["cpu"] = doc["cpu"]
        assert old==json.loads(text)
    else:
        output.write_text(text)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    for key in sys.argv[1:] or panel.PANELS:
        evaluate(key)
