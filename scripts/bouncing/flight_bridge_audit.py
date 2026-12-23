"""Offline table-only trajectory checks at camera times and logged readouts."""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from scripts.continual.bounce_flight_bridge import FlightBridge
from scripts.continual.bounce_relay import Relay


def feed(clock,center,active,sample):
    """Use only actual table heights. Neither clock receives wrist marks."""
    stamp,point = sample["stamp"],sample["point"]
    if sample["sampled"]>=active:
        clock.observe(SimpleNamespace(released=True,rest=None),center,stamp,point,None,None,None)
    if point is not None:
        clock.capture(stamp,point)


def predict(rows,i,skip,active,center):
    """Fresh prefix per target, censoring late observations and optional prior frame."""
    stamp = rows[i]["stamp"]
    clocks = Relay(),FlightBridge()
    for sample in rows[:i-skip]:
        if sample["sampled"]<=stamp:
            for clock in clocks:
                feed(clock,center,active,sample)
    previous = clocks[0].samples
    hold = previous[-1][1][2] if previous else None
    points = [clock.read(stamp,True) for clock in clocks]
    return [None if p is None else p[2] for p in points]+[hold]


def masked(data,skip=False):
    """Compare sensor-height proxies, with all rows up to activation retained."""
    rows,active = data["samples"],data["active"]
    for i,row in enumerate(rows):
        if row["point"] is None or row["stamp"]<=active or i==0:
            continue
        previous = rows[i-1]
        if skip and (previous["point"] is None or previous["sampled"]<=active
                     or previous["sampled"]>row["stamp"]):
            continue
        estimates = predict(rows,i,int(skip),active,data["center"])
        yield [None if z is None else 1000*abs(row["point"][2]-z) for z in estimates]


def summary(rows):
    matches = [(a,b) for a,b,_ in rows if a is not None and b is not None]
    added = [(a,b) for old,b,a in rows if old is None and b is not None]

    def compare(pairs):
        if not pairs:
            return dict(n=0)
        x,y = np.array(pairs).T
        return dict(n=len(pairs),prior_mae_mm=round(float(x.mean()),2),
                    bridge_mae_mm=round(float(y.mean()),2),
                    better=int((y<x).sum()),worse=int((y>x).sum()))

    return dict(targets=len(rows),matched=compare(matches),extra_vs_hold=compare(added),
                lost=sum(a is not None and b is None for a,b,_ in rows))


def live(data):
    """Replay input timestamps only, including the terminal feedback if present."""
    rows,active,center = data["samples"],data["active"],data["center"]
    counts = Counter()
    clock = FlightBridge()
    i = 0
    missing = False
    for exchange in [*data["exchanges"],data.get("terminal_feedback")]:
        if not exchange:
            continue
        t = exchange["sampled"]
        while i<len(rows) and rows[i]["sampled"]<=t:
            row = rows[i]
            feed(clock,center,active,row)
            if row["sampled"]>=active:
                if row["point"] is None:
                    missing = True
                elif missing:
                    counts["internal_gaps"] += 1
                    missing = False
            i += 1
        if t>=active:
            clock.read(t,True)
    counts.update(kind for _,_,kind in clock.bridged)
    return counts


def audit(folder):
    regular,masked_one,counts = [],[],Counter()
    for path in sorted(folder.glob("*.json")):
        data = json.loads(path.read_bytes())
        if (data.get("active") is None or data["summary"].get("demo")
                or data.get("wrist_relay",{}).get("profile")!="relay1"):
            continue
        regular.extend(masked(data))
        masked_one.extend(masked(data,skip=True))
        counts.update(live(data))
        counts["drops"] += 1
    return dict(logged_readout=counts,at_capture=summary(regular),
                previous_hidden=summary(masked_one))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder",type=Path,default=Path("runs/ready/drops"))
    print(json.dumps(audit(parser.parse_args().folder),indent=2))
