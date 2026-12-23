"""Compare idle wake-up opportunities, holding all logged image times fixed."""
import argparse
import json
from pathlib import Path
from statistics import mean,median

from scripts.continual.bounce_ready_latency import opportunity


def read(data,dispatch):
    """Keep motor and vision observations matched, even if a time moves earlier."""
    rows = data["exchanges"]
    i = next(j for j,r in enumerate(rows) if r["sampled"]==data["active"])
    j = max(j for j,s in enumerate(data["samples"]) if s["sampled"]==data["active"])
    frame = data["table_processing"][j]
    if not i or frame[0]!=data["samples"][j]["stamp"]:
        raise ValueError("No matching idle record or table timestamp")
    previous,trigger = rows[i-1:i+1]
    # Existing timer is represented by actual start, including OS jitter.
    return opportunity(previous,trigger,trigger["start"],frame,
                       data["onset"]["wrist"][j],dispatch=dispatch)


def audit(folder,dispatch=.0005):
    series = []
    costs = []
    faults = []
    idle_long = []
    verifications = []
    unlogged = 0
    for p in sorted(folder.glob("*.json")):
        d = json.loads(p.read_bytes())
        if (d.get("wrist_relay",{}).get("profile")!="react1" or
                d["summary"].get("demo") or d["active"] is None):
            continue
        series.append(read(d,dispatch))
        for row in d["exchanges"]:
            duration = 1000*(row["sampled"]-row["start"])
            costs.append(duration)
            if row["sampled"]<d["active"] and duration>30:
                idle_long.append(round(duration,2))
        fault = d["summary"].get("interval_fault")
        for r in [*d["exchanges"],fault]:
            if r and r.get("temperature_verification"):
                verifications.append(dict(file=p.name,since_trigger=round(1000*(r["sampled"]-d["active"]),1),
                                          verification=r["temperature_verification"]))
        if fault:
            faults.append(dict(status=round(fault["status_ms"],2),
                               interval=round(fault["interval_ms"],2),
                               since_trigger=round(1000*(fault["sampled"]-d["active"]),1)))
        elif d["summary"]["end"]=="Timing discontinuity":
            unlogged += 1
    if not series:
        raise ValueError("No physical react1 archive available")
    def stats(values):
        ms = [1000*t for t in values]
        return dict(n=len(ms),median=round(median(ms),3),mean=round(mean(ms),3),
                    maximum=round(max(ms),3)) if ms else dict(n=0)
    result = {k:stats([r[k] for r in series if r[k] is not None]) for k in series[0]}
    paired = [r["observed"]-r["wake"] for r in series if r["wake"] is not None]
    result.update(wake_gain=stats(paired),missed=len(series)-len(paired),
                  earlier=sum(g>.000001 for g in paired),dispatch=1000*dispatch,
                  status_median=round(median(costs),3),idle_stalls=idle_long,
                  failed_active_reads=faults,missing_fault_records=unlogged,verified_reads=verifications)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    parser.add_argument("--dispatch-ms",type=float,default=.5)
    args = parser.parse_args()
    print(json.dumps(audit(args.folder,args.dispatch_ms/1000),indent=2))
