"""CL2070 post hoc. Hold each pair of JPEG streams fixed and change assignment."""
from dataclasses import replace
import json
from statistics import median
from time import process_time

import numpy as np

from . import rebound_pair_score as fixture, passive_turn70_wait as review
from .passive_turn70_live import ROOT, archive


def streams(group, stress):
    base, cfg = fixture.scene(202902, group, stress)
    sample, hits = fixture.release(fixture.court.config(base, law=fixture.law(.62, True)))
    rig = replace(cfg["rig"], blade_gain=1.)
    result = []
    for k, name in enumerate(("side", "wrist")):
        sensor = fixture.lens._Stream(cfg[name], bool(k), rig, "mjpg", 6*cfg["seed"]+3*k)
        sensor.next -= .4
        result.append(list(sensor.read_until(14/30., sample, 0.)))
    return (*result, hits[:2,3])


def assign(side, wrist, delay, latest):
    blades = [face for t,_,face,_ in side if face is not None and t+delay <= 0]
    if len(blades)<3:
        return
    rows = []
    for t,_,face,ball in side:
        if t < -.20:
            continue
        now = int(np.ceil(30*(t+delay)))/30.
        if now > 14/30.:
            continue
        ready = [w for w in wrist if t-.065<w[0]<=t+.05 and w[1]<=now]
        pair = ready[-1] if latest and ready else min(ready, key=lambda w:abs(w[0]-t), default=None)
        other = None if pair is None else pair[3]
        rows.append(dict(stamp=t, sampled=now, marks=[face[:2] if face else None,ball,other],
                         wrist=pair[:2] if other else None))
    return json.loads(fixture.pack(dict(profile="wait1", blade=np.median(blades, axis=0).tolist(), rows=rows)))


def evaluate(group, stress):
    side, wrist, hits = streams(group, stress)
    results = []
    for delay in (.00450, .00481):
        records = [assign(side,wrist,delay,x) for x in (False,True)]
        assert all(records)
        n = sum(a["wrist"] != b["wrist"] for a,b in zip(*[r["rows"] for r in records],strict=True))
        origin = records[0]["rows"][0]["stamp"]
        for label,record in zip(("nearest","latest"),records,strict=True):
            out = review.assess(record)
            at = origin+out["sampled_ms"]/1000. if "sampled_ms" in out else None
            lead = (hits[1]-at)*1000. if at is not None and len(hits)>1 else None
            results.append(dict(group=group, stress=stress, mode=label, delay=delay, changed=n,
                                side=len(record["rows"]), at=at, lead=lead, result=out))
    return results


def main():
    import cv2
    cv2.setNumThreads(1)
    started = process_time()
    rows = [v for i in range(12) for stress in (False,True) for v in evaluate(i,stress)]
    panels = []
    for stress in (False,True):
        for delay in (.00450,.00481):
            a,b = ([r for r in rows if r["stress"]==stress and r["delay"]==delay and r["mode"]==m]
                   for m in ("nearest","latest"))
            counts = [sum(r["at"] is not None for r in subset) for subset in (a,b)]
            lead = [r["lead"] for r in b if r["lead"] is not None]
            panels.append(dict(stress=stress, delay=delay, counts=counts, n=len(a),
                               changed_marks=sum(r["changed"] for r in a), side=sum(r["side"] for r in a),
                               changed_turn=sum(x["at"]!=y["at"] for x,y in zip(a,b,strict=True)),
                               lead_ms=median(lead) if lead else None))
    out = dict(cpu=process_time()-started, panels=panels, rows=rows)
    archive.save(ROOT/"pairing.json.gz", out)
    print(panels, out["cpu"])


if __name__ == "__main__":
    main()
