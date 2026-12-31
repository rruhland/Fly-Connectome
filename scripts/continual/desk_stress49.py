"""CL2049. Hold the measured arm hypothesis and change the direct learner."""
from dataclasses import asdict, replace
from pathlib import Path
from time import process_time
from unittest.mock import patch
import json
import sys

import numpy as np

from . import desk_fit48 as fitted, surface_return44_play as previous
from .surface_return44_play import trial, live, delivery, dev, reviewed

ROOT = Path("artifacts/cl2049_desk_stress")
PLAN = ROOT/"PROTOCOL.md"
SELECTION = fitted.ROOT/"selection.json"
CHOICES = ("same", "early", "late")
ROLES = ("stock", "carry", "frozen", "first")
SEED = 204900
N = 8


def sources():
    return previous.sources() | {Path(__file__), PLAN, SELECTION, Path(fitted.__file__),
        fitted.ROOT/"fit.npz", Path(reviewed.__file__), Path(dev.cameras.__file__)}


def conditions():
    d = json.loads(SELECTION.read_bytes())
    assert delivery.pins(map(Path,d["pins"]))==d["pins"]
    with np.load(fitted.ROOT/"fit.npz") as f:
        x, a, arrivals = [f[k] for k in ("candidates","measurements","incoming")]
    assert fitted.shortlist(x,a[:,:4]) == (d["best"],d["chosen"])
    return x[d["chosen"]], arrivals[d["chosen"]], d["chosen"]


def release(arrival):
    p,v = (np.asarray(a,dtype=float).copy() for a in arrival)
    if v[2] >= 0. or not np.isfinite([p,v]).all():
        raise ValueError("Not falling")
    lead = -v[2]/9.81
    p -= v*lead
    p[2] -= 4.905*lead**2
    v[2] = 0.
    return p,v,lead


def camera(x,i,j,mode):
    optics = dev.cameras
    # Exposure age here drives the rendered lens. No real calibration is implied.
    side = replace(optics.SIDE, age_s=x[0]/1000., process_s=.00481)
    seed = SEED+100*i+j
    pair = optics.Cameras(seed, mode=mode, side=side)
    return reviewed.IMAGES.Render(pair,seed,"drop") if mode=="mjpg" else pair


def agent(actor, params):
    side, cues = live.coefficients("side")
    obj = trial.Session(actor.weights(),side,actor.estimate().values(),cues=cues,empty=None)
    obj.attach(params,0.)
    obj.noise = 0.
    obj.vision = live.replay.Optics("paired")
    return obj


def play(p,kernel,sensor,player):
    with patch.object(live.s,"c",delivery.Apparatus(kernel)):
        r,log,dense = live.s.run(p,player,live.replay.Delivery(sensor,player.vision),details=True)
    r.pop("decision_ms")
    trace = live.guard.Trace()
    calls = []
    for obs,req,ack in log:
        trace.observe(obs,req,ack)
        calls.append([obs.time,list(obs.q),list(obs.ref),obs.blade,[asdict(f) for f in obs.frames],
                      req.enabled,req.ended,req.reason])
    reading = trace.reading()
    r.update(reading=live.records.bank.pack(reading),
             reason=next((req.reason for _,req,_ in log if req.ended),
                         "timeout" if r["active"] else "waiting"),
             late=bool(r["active"] and r["hits"] and r["start"]/30 >= r["hits"][0][3]),
             log=calls)
    dev.audit(p,kernel,r,dense)
    r["small"] = dev.score.streak(r["hits"][:len(r["clearance"])],r["clearance"],.025)
    live.replay.verify(r)
    return r,reading


def update(k, actor, reading):
    if k in ("stock","carry") or (k=="first" and actor.count==0):
        actor.update(reading)


def room(i,body,mode,info):
    path = ROOT/f"{mode}-{body}-{i}.json.gz"
    if path.exists():
        delivery.read(path)
        return
    if body not in CHOICES or mode not in ("proxy","mjpg") or (mode=="mjpg" and body!="same"):
        raise ValueError("Unknown test")
    t = process_time()
    xs, offers, ids = info
    x = xs[i]
    kernel = np.array(delivery.read(delivery.fit.FIT)["kernels"][body])
    params = np.load(previous.MOTOR)["params"]
    players = {k: live.prior.player("curve") for k in ROLES}
    histories = {k: [] for k in ROLES}
    rows = []
    for j,arrival in enumerate(offers[i]):
        position,velocity,lead = release(arrival)
        p, = fitted.parameters(x[None],position,velocity)
        cache = {}
        for k,actor in players.items():
            data = np.zeros_like(params) if k=="stock" else params
            token = data.tobytes(),actor.weights().tobytes(),actor.estimate().values().tobytes()
            if token not in cache:
                row,reading = play(p,kernel,camera(x,i,j,mode),agent(actor,data))
                row.update(delay=lead,params=p.tolist(),j=j,i=i)
                cache[token] = len(rows),reading
                rows.append(row)
            r,reading = cache[token]
            old = actor.save()
            update(k,actor,reading)
            histories[k].append(dict(row=r,before=old,after=actor.save()))
        if j==0:
            assert len(cache)==2
    elapsed = process_time()-t
    print(mode,body,i,ids[i],len(rows), {k:[sum(rows[v["row"]][field] for v in h)
                 for field in ("active","combined","small")] for k,h in histories.items()},
          round(elapsed,2),flush=True)
    delivery.store(path,dict(i=i,model=ids[i],mode=mode,body=body,condition=x.tolist(),cpu=elapsed,
                             histories=histories,rows=rows,pins=delivery.pins(sources())))


if __name__ == "__main__":
    import cv2
    cv2.setNumThreads(1)
    data = conditions()
    for option in sys.argv[1:]:
        mode,body = option.split("-")
        for i in range(N):
            room(i,body,mode,data)
