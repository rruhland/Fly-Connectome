"""Offline host timing from recorded camera, LeLab and encoder exchanges.

The table timestamp is assigned *after* camera.read returns. Its age cannot
measure the shutter or USB delay. The encoder read overlaps table processing
and waiting. Timing to acknowledgement includes verification after writing.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from scripts.continual.bounce_pipeline import validate_retained


def metrics(values):
    if not values:
        return None
    p50,p95 = np.percentile(values,[50,95])
    return dict(n=len(values),p50=round(float(p50),2),p95=round(float(p95),2))


def exchanges(data):
    """First causal sample, grouped host timings and duplicate opportunity."""
    active = data["active"]
    rows = [r for r in data["exchanges"] if r["sampled"]>=active]
    if not rows:
        return None
    validate_retained(rows)
    first = rows[0]
    frames = {stamp:(end,native) for stamp,end,native in data.get("table_processing",())}
    fresh = [s["stamp"] for s in data["samples"] if s["sampled"]==active
             and s["stamp"] in frames and frames[s["stamp"]][0]<=active]
    if not fresh or first["sampled"]!=active:
        return None
    stamp = max(fresh)
    end,native = frames[stamp]
    times = dict(table_processing=[1000*(end-stamp)],
                 processed_to_feedback=[1000*(active-end)],
                 first_choose_and_convert=[1000*(first["before_write"]-active)],
                 first_write_and_verify=[1000*(first["ack"]-first["before_write"])],
                 table_stamp_to_ack=[1000*(first["ack"]-stamp)],
                 encoder_status=[1000*(r["sampled"]-r["start"]) for r in rows],
                 choose_and_convert=[1000*(r["before_write"]-r["sampled"]) for r in rows],
                 write_and_verify=[1000*(r["ack"]-r["before_write"]) for r in rows if r["wrote"]],
                 retain_verify=[1000*(r["ack"]-r["before_write"]) for r in rows if r.get("retained")],
                 interval=[1000*(b["sampled"]-a["sampled"]) for a,b in zip(rows,rows[1:])])
    measured = [r for r in rows if "sensed" in r]
    for name,left,right in (("observe","sampled","sensed"),("choose","sensed","chosen"),
                            ("convert","chosen","before_write")):
        times[name] = [1000*(r[right]-r[left]) for r in measured]
        if "sensed" in first:
            times["first_"+name] = [1000*(first[right]-first[left])]
    motion = data["summary"].get("motion")
    if motion and motion.get("response_ms"):
        for j,name in enumerate(("shoulder","elbow","wrist"),1):
            lag = motion["response_ms"][j]
            if lag is not None:
                times[name+"_resolved_response"] = [lag]
    # The actual decision also checks live calibration, settings, speeds,
    # accelerations and cap readback. Old recordings only bound opportunities.
    matches = [r for p,r in zip(rows,rows[1:])
               if r["issued"]==r["ref"]==p["issued"] and p.get("output_caps_raw")
               and r.get("output_caps_raw")==p["output_caps_raw"]]
    counts = dict(exchanges=len(rows),writes=sum(r["wrote"] for r in rows),
                  unchanged_with_same_caps=len(matches),
                  retained=sum(bool(r.get("retained")) for r in rows))
    return ("native" if native else "monitor"),times,counts


def waiting(data):
    """Count unpaired marks while locked in the last untriggered window."""
    rows = data.get("rows",[])
    locks = iter(data.get("locks",[]))
    pending = next(locks,None)
    locked = False
    counts = dict(locked=0,blank_table=0,wrist_only=0,max_blank_run=0)
    run = 0
    for r in rows:
        while pending is not None and pending[0]<=r["sampled"]:
            locked = pending[1]
            pending = next(locks,None)
        blank = locked and r["marks"][1] is None
        counts["locked"] += int(locked)
        counts["blank_table"] += int(blank)
        counts["wrist_only"] += int(blank and r["marks"][2] is not None)
        run = run+1 if blank else 0
        counts["max_blank_run"] = max(counts["max_blank_run"],run)
    return dict(reason=data.get("reason"),**counts)


def audit(folder,speed=100):
    groups = {}
    for p in sorted((folder/"drops").glob("*.json")):
        data = json.loads(p.read_bytes())
        if (data.get("active") is None or data["summary"].get("demo")
                or data.get("speed_deg_s")!=speed):
            continue
        run = exchanges(data)
        if run is None:
            continue
        source,times,counts = run
        name = source+" "+str(data.get("strong_wrist","standard"))
        if "damping" in data:
            name += " damped"
        if "clearance" in data:
            name += " "+data["clearance"]
        if data.get("wrist_relay",{}).get("profile")=="bridge2":
            name += " continuous"
        group = groups.setdefault(name,dict(drops=0,counts=defaultdict(int),ms=defaultdict(list)))
        group["drops"] += 1
        for key,n in counts.items():
            group["counts"][key] += n
        for key,values in times.items():
            group["ms"][key].extend(values)
    for group in groups.values():
        group["ms"] = {k:metrics(v) for k,v in group["ms"].items() if v}
    latest = folder/"waiting"/"latest.json"
    return dict(speed_deg_s=speed,groups=groups,
                last_wait=waiting(json.loads(latest.read_bytes())) if latest.exists() else None)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready"))
    parser.add_argument("--speed",type=int,default=100)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder,args.speed),indent=2))
