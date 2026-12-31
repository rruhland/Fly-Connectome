"""Unannounced grip changes. Outcome gates are privileged diagnostics only."""
from dataclasses import replace
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import learned_aim146_panel as pilot, pitch_share127_factors as shift
from .learned_aim146_lab import ROOT, delivery, sample, read, prior

ROLES = ("carry","neutral","first","zero","requested","earlier","boundary",
         "success","failure","mirrored")
TAPE = ROOT/"change.npz"
OUT = ROOT/"change.json"
SEED = 2146300
PLAN = ROOT/"TRANSFER.md"


def draw(seed):
    d = prior.sample(seed,16,18,True)
    p = d.p[:,6:12]
    p[:] = shift.slope(p,-p[...,108])
    np.testing.assert_array_equal(d.p[:,:6,108],d.p[:,12:,108])
    np.testing.assert_array_equal(d.p[:,:6,108],-p[...,108])
    return d


def lesson(flow,key,lift):
    if flow is None or key == "success" and not lift or key == "failure" and lift:
        return None
    if key == "mirrored":
        return replace(flow,after=-flow.after)
    return flow


def history(d,key,fit,old,w,name):
    n,m = d.p.shape[:2]
    public = key if key in pilot.ROLES else "carry"
    motor = np.zeros((n,10))
    state = [pilot.memory(public,fit,old) for _ in range(n)]
    results = []
    for j in range(m):
        if key == "boundary" and j in (6,12):
            # Extra information resets only posture. Face learning continues.
            state = [pilot.memory(public,fit,old) for _ in range(n)]
        target = np.array([h.propose() for h in state])
        scores,tapes = sample(d,j,w,name,target,motor)
        achieved = tapes[:,0,8:11]+target
        marks = []
        for i,h in enumerate(state):
            flow = read(tapes[i])
            # Privileged ablations can withhold a lesson, never change its sign.
            evidence = lesson(flow,key,scores[i,1] >= 1) if key in ("success","failure") else (
                lesson(flow,key,None))
            written = h.receive(evidence,achieved[i],target[i])
            marks.append([0. if flow is None else flow.after,flow is not None,written])
        results.append(np.column_stack((scores[:,1:4],scores[:,13],target,achieved,marks)))
    return np.stack(results,axis=1)


def summarize(z):
    for a in z:
        np.testing.assert_array_equal(a[:,0,:12],z[0,:,0,:12])
    np.testing.assert_array_equal(z[0,:,:6],z[ROLES.index("boundary"),:,:6])
    result = {}
    for key,a in zip(ROLES,z,strict=True):
        powers = a[:,:,0]
        points = pilot.points(powers)
        delta = points-pilot.points(z[1,:,:,0])
        stages = []
        for j in (0,6,12):
            part = powers[:,j:j+6]
            effect = delta[:,j+1:j+6].sum(axis=1)
            stages.append(dict(all=pilot.counts(part),first=pilot.counts(part[:,0]),
                               later=pilot.counts(part[:,1:]),versus_neutral=delta[:,j:j+6].sum(axis=0).tolist(),
                               later_omitting=int(effect.sum()-max(0,effect.max()))))
        result[key] = dict(count=pilot.counts(powers),lifts=int(powers.sum()),
                           weak=pilot.counts(a[...,1]),strong=pilot.counts(a[...,2]),
                           observed=int(a[...,11].sum()),learned=int(a[...,12].sum()),
                           by_index=[pilot.counts(y) for y in powers.T],stages=stages)
    return result


def main():
    t = process_time()
    files = {PLAN,Path(__file__),Path(shift.__file__),pilot.REPORT}
    w,fits,old = pilot.parameters(files)
    data = {}
    report = {}
    for name,weights in w.items():
        stack = []
        for i in range(8):
            d = draw(SEED+i)
            stack.append(np.stack([history(d,key,fits[name],old,weights,name) for key in ROLES]))
            print(name,i,round(process_time()-t,1),flush=True)
        data[name] = np.concatenate(stack,axis=1)
        report[name] = summarize(data[name])
        print(name,{k:r["count"] for k,r in report[name].items()},flush=True)
    with TAPE.open("xb") as f:
        np.savez_compressed(f,**data)
    with OUT.open("x") as f:
        json.dump(dict(results=report,order=ROLES,pins=delivery.pins(files|{TAPE}),
                       cpu=process_time()-t),f,allow_nan=False,indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
