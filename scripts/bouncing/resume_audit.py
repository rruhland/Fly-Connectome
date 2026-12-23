"""Check matched restarts and score the effect of pitch memory on rendered drops."""
import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from scripts.continual.bounce_pitch import response
from scripts.continual.bounce_resume import Refresh

from .cadence_audit import differences, verify
from .residual_score import divergence
from .unwind_audit import report


def replay(record):
    """What could be inferred before each archived command, using its past only?"""
    active = record["active"]
    if active is None:
        return None
    log = []
    observe = Refresh(lambda a,b,c,w:w,lambda:(log,active))
    available = wrist = None
    for r in record["exchanges"]:
        if r["sampled"]<active:
            continue
        # Read the projection before adding feedback from this exchange.
        observe(None,None,None,0.)
        ms = round(1000*(r["sampled"]-active))
        if available is None and observe.weight is not None:
            available = ms
        if wrist is None and log and np.degrees(log[0]["q"][3]-r["q"][3])>=.2:
            wrist = ms
        log.append(r)
    durations = [1000*(r["ack"]-r["sampled"]) for r in log if r["wrote"]]
    return dict(samples=len(log),median_ack_ms=round(median(durations),2) if durations else None,
                wrist_ms=wrist,available_ms=available,learned=observe.weight,
                final_travel_deg=response(log,active))


def check(row,independent,*,continuous=False):
    # Common clocks, scene, acquisition and drive, intentionally different histories.
    verify(row,"controls")
    base = row["prior"]
    for k,r in row.items():
        keeps_window = k=="prior" or (continuous and k in ("warm","weaker"))
        if not keeps_window and r["carried"]:
            raise ValueError("A restart kept the response window")
        if k in ("relative","online","optical") and r["weight"]!=0.:
            raise ValueError("A reset kept the previous pitch")
        if independent:
            continue
        if k in ("resume","motor","warm") and r["weight"]!=base["weight"]:
            raise ValueError("Unmatched donor pitch")
        edge = True if k in ("relative","online","motor") else base["weight"]==0.
        if r["edge_enabled"]!=edge:
            raise ValueError("Unexpected optical gate")
        if k in ("online","warm"):
            start = row["relative" if k=="online" else "resume"]
            change = divergence(r,start)
            if r["at"]!=start["at"] or (change is not None and
                    (r.get("learned") is None or change-r["at"]<83)):
                raise ValueError("Change before current pitch evidence")


def audit(panels):
    if len({p["study"][:-2] for p in panels})!=1:
        raise ValueError("Expected one restart study")
    seeds = set()
    rows = []
    for p in panels:
        for case in p["cases"].values():
            for i,row in enumerate(case["rows"]):
                seed = case["first"]+i
                if seed in seeds:
                    raise ValueError("Duplicate drop")
                seeds.add(seed)
                continuous = p["study"].startswith("switch")
                check(row,continuous or p["study"].startswith("controls"),continuous=continuous)
                rows.append(row)
    scores = {}
    for k,v in report(panels).items():
        trials = [row[k] for row in rows]
        s = {j:v[j] for j in ("n","acquired","triggered","up","settled","repeat",
                               "early","changed","triple_return")}
        s.update(restored=sum(t["weight"] is not None and t["weight"]>0 for t in trials),
                 observed=sum(t.get("learned") is not None for t in trials),
                 **differences(panels,k,"relative"))
        scores[k] = s
    return scores


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--archive",action="store_true",help="Inspect recorded drop logs instead")
    cli.add_argument("paths",nargs="+",type=Path)
    args = cli.parse_args()
    records = [json.loads(p.read_bytes()) for p in args.paths]
    result = [replay(r) for r in records] if args.archive else audit(records)
    print(json.dumps(result,indent=2,allow_nan=False))
