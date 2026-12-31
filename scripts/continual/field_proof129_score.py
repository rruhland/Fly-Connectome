"""Validate CL2129 paired optical and responsive comparisons."""
from collections import Counter
import csv
import json
from pathlib import Path
from statistics import median
import sys
from time import process_time

import numpy as np

from . import field_proof129_replay as verify, ready_clock92_score as prior
from .field_proof129_play import (ROOMS, ROOT, ROLES, active, audit, base, dependencies,
                                 pilot, second, sim, reader)


def canonical(pins):
    # Archived run directories may differ. Keep the exact code digests.
    files = {("scripts/"+k.split("/scripts/")[-1] if "/scripts/" in k else k):v
             for k,v in pins["files"].items()}
    assert len(files)==len(pins["files"])
    return verify.plain(dict(pins, files=files))


def waiting():
    cpu=0.
    plain = {}
    second_rows = {}
    for name in second.FAMILIES:
        a = pilot.load(name)
        b = pilot.load("second-"+name)
        cpu += a["cpu"]+b["cpu"]
        extra = () if name=="pilot" else second.shift.dependencies()
        assert canonical(a["pins"])==canonical(pilot.pins(*extra))
        assert canonical(b["pins"])==canonical(pilot.pins(*second.dependencies(),ROOT/f"{name}.json.gz"))
        plain[name]=a["rows"]
        second_rows[name]=(a["rows"],b["rows"])
    shifted = plain["varied"]+plain["striped"]
    compare = audit.compare(second_rows)
    early = {k:dict(scene=audit.split(x),timing=audit.timing(x),lead=audit.passive(x))
             for k,x in plain.items()}
    camera = [r for _,data in second_rows.values() for r in data]
    compare["timing"]=audit.timing(camera)
    offsets = [1000.*(t[1]-t[0]) for a in camera if (t:=second.signal(a)) and all(t)
               and a["scene"] in audit.FREE]
    compare["earlier"] = dict(n=len(offsets),median_ms=median(offsets))
    return dict(early=early,changed=audit.decide(shifted),dual=compare),cpu


def power(rows):
    def counts(k):
        return [sum(a["levels"][k]>=n for a in rows) for n in (1,2,3,4,8)]
    return dict(n=len(rows),active=sum(a["active"] for a in rows),
        updated=sum(a["after"]["count"]-a["before"]["count"] for a in rows),
        levels={k:counts(k) for k in ("25","45","50")}, total=sum(a["power"] for a in rows),
        median=median(a["power"] for a in rows),best=max(a["power"] for a in rows))


def at_contact(rows,k):
    subset=[a for a in rows if len(a["hits"])>k]
    if not subset:
        return dict(n=0)
    h=[a["hits"][k] for a in subset]
    return dict(n=len(h), outward=sum(e[0]>.05 for e in h),
        median_face_mm_s=1000*median(e[0] for e in h), median_rise_mm=1000*median(e[1] for e in h),
        median_radius_mm=1000*median(e[2] for e in h),
        before_cue=sum(e[3]<=a["start"] for e,a in zip(h,subset)),
        before_ack=sum(e[3]<=a["ack"] for e,a in zip(h,subset)),
        moved_earlier=sum(bool(a["first_motion"] and e[3]>a["first_motion"]) for e,a in zip(h,subset)),
        median_lead_ms=1000*median(e[3]-a["ack"] for e,a in zip(h,subset)))


def summarize(rows):
    def avg(k):
        return np.mean([a[k] for a in rows],axis=0).tolist()
    accepted=[a for a in rows if a["active"]]
    return dict(all=power(rows),initial=power([a for a in rows if a["j"]==0]),
        later=power([a for a in rows if a["j"]]),rooms=[power(rows[n:n+8]) for n in range(0,len(rows),8)],
        motion=avg("motion"),axes=avg("axes"),held=avg("held"),held_axes=avg("held_axes"),
        active_motion=np.mean([a["motion"] for a in accepted],axis=0).tolist(),
        active_held=np.mean([a["held"] for a in accepted]).item(),
        retained=sum(a["retained"] for a in rows), moved=sum(a["moved"] for a in rows),
        reads=sum(a["reads"] for a in rows),end=Counter(a["end"] for a in rows),
        timing=audit.timing(rows),contacts=[at_contact(rows,k) for k in range(4)],
        starts=Counter(a["timings"][i][0] for a in accepted for i,x in enumerate(a["record"]["exchanges"])
                       if x["sampled"]==a["start"]),
        first_steps=Counter(str(r["issued"][0][1:4]) for r in accepted),
        mixed=Counter(positive=sum(sum(r["issued"][0][1:4])>0 for r in accepted),
                      negative=sum(sum(r["issued"][0][1:4])<0 for r in accepted)))


def camera(rows):
    raw = list(csv.DictReader(sim.blob(sim.SOURCE+"optical.csv").decode().splitlines()))
    def group(series):
        return dict(n=len(series), median=median(max(v) for v in series),
                    peak=[max(v) for v in series],enlarged=sum(max(v)>1.45 for v in series))
    physical=[[float(f["ball_radius_ratio"]) for f in raw if int(f["id"])==j
               and 0<=float(f["read_ms"])<=150 and f["ball_radius_ratio"]] for j in range(51,59)]
    rendered=[]
    for r in rows[:8]:
        record=r["record"]
        attempt=reader.parse(record)
        tracker = active.base.field_vision.Observer()
        for s in attempt.steps:
            o=s.observation
            tracker.observe(o)
            if o.active:
                break
        rendered.append([f.ball[2]/tracker._rest.radius for s in attempt.steps
            if s.observation.active and s.observation.since_activation<=.15
            for f in s.observation.frames if f.ball])
    return dict(physical=group(physical), simulated=group(rendered))


def play():
    model=base.settings()
    pin=canonical(pilot.pins(*dependencies()))
    groups={k:[] for k in ROLES}
    dense={k:[] for k in ("both","frozen")}
    cpu=0.
    for room in range(len(ROOMS)):
        data=pilot.load(f"play-{room}")
        cpu+=data["cpu"]
        assert canonical(data["pins"])==pin and data["room"]==room
        memory={k:active.Curve() for k in ROLES}
        for j in range(8):
            cache=verify.Waiting(room,j)
            for key,rows in groups.items():
                row=data["groups"][key][j]
                assert (row["i"],row["j"])==(room,j)
                memory[key]=verify.reissue(row,model,key,memory[key],cache)
                movement=verify.restore(cache.params,row)
                if key in dense:
                    dense[key].append(movement)
                rows.append(row)
            print("verified",room,j,flush=True)
    a,b=groups["both"],groups["frozen"]
    total={k:summarize(rows) for k,rows in groups.items()}
    contrast={k:prior.contrast(a,v) for k,v in groups.items() if k!="both"}
    contrast["clock"]=prior.contrast(groups["charged"],groups["original"])
    causal=prior.causal(a,b,dense["both"],dense["frozen"])
    return dict(total=total,paired=contrast,learning=causal,camera=camera(groups["original"])),cpu


def main():
    import cv2
    cv2.setNumThreads(1)
    if not __debug__:
        raise ValueError("Assertions required")
    start=process_time()
    result,cpu=waiting()
    if result["dual"]["passed"]:
        result["play"],add=play()
        cpu+=add
    result["production_cpu"]=cpu
    encoded=(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
    target=ROOT/"summary.json"
    if sys.argv[1:]==["--record"]:
        with target.open("xb") as f:
            f.write(encoded)
    assert target.read_bytes()==encoded
    print("cpu",round(process_time()-start,2))


if __name__=="__main__":
    main()
