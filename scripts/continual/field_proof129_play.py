"""Responsive free-drop development only. No hardware interface.

Adapt CL2092 to evaluate cues on the actually consumed pairs, charge for
candidate checks and audit the real issued targets before committing memory.
"""
from dataclasses import asdict
import gzip
import json
from pathlib import Path
import sys
from time import process_time

import numpy as np

from . import field_proof129_second as second, field_proof129_audit as audit
from .field_proof129_second import ROOT, active, base, pilot, sight, sim

reader = active.reader
ROOMS = (("pilot",0,"drop"), ("pilot",1,"drop"),
         ("striped",4,"open"), ("striped",4,"follow"))
ROLES = {"original":"paired","charged":"paired","both":"both","frozen":"both",
         "later":"late","slow":"both"}


def charge(key, event):
    if key=="original":
        return 0.
    if event=="late" or (event=="early" and key=="slow"):
        return .010
    return .005 if event=="early" else 0.


def learn(data, curve, trace):
    attempt = reader.parse(data)
    reasons = list(attempt.reasons)
    if not trace.ref:
        reasons.append("no overlapping active receipts")
    arcs = active.policy.guarded(trace.points[:28]) if trace.enabled else ()
    if not arcs:
        reasons.append("no supported turn")
    if not reasons:
        lag = active.policy.response(trace.ref,trace.q) if len(trace.q)>=9 else None
        curve = curve.update(arcs,lag)
    return curve,reasons


def attempt(room, j, model, key, curve):
    name, i, scene = ROOMS[room]
    p, world, view = second.setup(name,i,j,scene)
    if view.blade is None:
        return dict(record=None,end="missing registration",active=False,power=0,
                    timings=[],reasons=["missing registration"]),curve
    cad = sim.Cadence("ready",j)
    home = ref = p[:5].tolist()
    record = sim.envelope(home, view.blade, view.start)
    actor = sight.Actor(model, curve, ROLES[key])
    trace = active.Trace()
    timings = []
    stop, expiry = "Time limit", 2.
    while cad.now<2.-1e-8:
        now = cad.now
        enc, history = world.read(max(0.,now))
        frames = view.take(now,history)
        q = (p[:5]+np.r_[0., np.rint(enc), 0.]*sim.TICK).tolist()
        obs = reader.Observation(now-cad.first, None, tuple(q), tuple(ref), None, None, view.blade,
                                 sim.shift(frames,cad.first), False,False,True)
        req = second.decision(actor, obs, view, frames, cad, timings)
        sim.capture(record,frames,now)
        if req.ended:
            assert req.reason=="expired" and record["active"] is not None
            record["terminal_feedback"] = dict(sampled=now,q=q,ref=ref)
            stop, expiry = "Optical stream expired", now
            break
        step = [round(x/sim.TICK) for x in req.change]
        issued = [v+n*sim.TICK for v,n in zip(ref,step,strict=True)]
        first = req.enabled and record["active"] is None
        if first:
            assert now>=0.
            record["active"] = now
        wrote = bool(first or any(step))
        retained = req.enabled and not wrote
        delays = cad.stages(wrote) if req.enabled else (.0004,.0001,.00004,.0001)
        sensed = now+delays[0]+charge(key, actor.tracker.event)
        chosen = sensed+delays[1]
        before = chosen+delays[2]
        ack = before+delays[3]
        if req.enabled:
            world.receive(ack,active.base.counts(issued,home)[1:4])
        event = reader.Receipt(tuple(issued),ack-cad.first,wrote,retained,False,False,True)
        actor.accept(event)
        trace.observe(obs,req,event)
        line = dict(start=now-cad.duration,sampled=now,sensed=sensed,chosen=chosen,before_write=before,
                    ack=ack,q=q+[0.],ref=ref+[0.],issued=issued+[0.],late=False,wrote=wrote,
                    request=[x/reader.STRIDE for x in req.change])
        if req.enabled:
            line.update(output_caps_raw=[0]*6,retained=retained)
        record["exchanges"].append(line)
        ref = issued
        if not cad.next(frames,req.enabled):
            stop,expiry = "Timing discontinuity",cad.now
            break
    record["summary"] = dict(demo=False,role="pan",cycles=len(record["exchanges"]),
        captures=len(record["samples"]),detected_release=record["active"] is not None,end=stop)
    if stop=="Timing discontinuity":
        record["summary"]["interval_fault"] = {"interval_ms":cad.gap*1000}
    learned, reasons = learn(record,curve,trace)
    if key=="frozen":
        learned = curve
    out = sim.grade(world,record,expiry)
    out["tail"] = sim.tail(view,world,expiry) if out["active"] else []
    out.update(record=record, end=stop, until=expiry, reasons=reasons, timings=timings,
               checks=actor.tracker.checks, turn=actor.tracker.turn, extended=cad.extended,
               substituted_timing=cad.replaced)
    return out, learned


def passage():
    cases = {k:(pilot.load(k)["rows"],pilot.load("second-"+k)["rows"]) for k in second.FAMILIES}
    return audit.compare(cases)


def dependencies():
    return (*second.dependencies(), Path(__file__), Path(audit.__file__),
            *(ROOT/f"second-{n}.json.gz" for n in second.FAMILIES),
            *(base.ROOT/f"mjpg-{i}.json.gz" for i in range(2)))


def run(room):
    import cv2
    cv2.setNumThreads(1)
    name = f"play-{room}"
    if room not in range(len(ROOMS)) or (ROOT/f"{name}.json.gz").exists():
        raise ValueError(name)
    start = process_time()
    inputs = pilot.pins(*dependencies())
    model = base.settings()
    memory = {key:active.Curve() for key in ROLES}
    groups = {key:[] for key in ROLES}
    original = json.load(gzip.open(base.ROOT/f"mjpg-{room}.json.gz"))["groups"]["ready"] if room<2 else None
    for j in range(8):
        for k, rows in groups.items():
            before = memory[k]
            row, memory[k] = attempt(room,j,model,k,before)
            if original and k=="original":
                for field in ("dense_hash","record","power","held","motion"):
                    assert row[field] == original[j][field],(room,j,field)
                assert asdict(memory[k])=={n:tuple(v) if isinstance(v,list) else v
                                           for n,v in original[j]["after"].items()}
            if k=="frozen" and j==0:
                assert row["record"]==groups["both"][j]["record"]
            rows.append(dict(row, i=room, j=j, before=asdict(before),after=asdict(memory[k])))
            print(room,j,k,row["start"],row["power"],memory[k].count,row["end"],
                  round(process_time()-start,1),flush=True)
    pilot.store(name,dict(room=room, groups=groups, pins=inputs, cpu=process_time()-start))


if __name__=="__main__":
    if not __debug__ or not passage()["passed"]:
        raise ValueError("Movement comparison withheld")
    for room in sys.argv[1:]:
        run(int(room))
