"""Audit carried-ball simulations by motion, drive and actual movement."""
import argparse
import json
from pathlib import Path

import numpy as np

from .cadence_audit import verify


def trials(panels):
    seeds = set()
    for p in panels:
        for drive,c in p["cases"].items():
            for i,row in enumerate(c["rows"]):
                seed = c["first"]+i
                if seed in seeds:
                    raise ValueError("Duplicate carried motion")
                seeds.add(seed)
                verify(row,"controls")
                base = row["prior"]
                if base["at"]!=row["relative"]["at"]:
                    raise ValueError("Wrist adjustment changed release time")
                for r in row.values():
                    if (r["case"]!=base["case"] or r["hits"] or r["weight"]!=0. or
                            r["carried"] or r["end"]!="carried"):
                        raise ValueError("Expected a matched non-drop from rest")
                    if r["peak_mm"]<r["rise_mm"] or (not r["trigger"] and r["peak_mm"]):
                        raise ValueError("Inconsistent blade movement")
                yield seed,drive,row


def score(rows,k):
    runs = [row[k] for row in rows]
    active = [r for r in runs if r["trigger"]]
    moved = [r["peak_mm"] for r in active]
    return dict(n=len(runs),acquired=sum(r["acquired"] for r in runs),started=len(active),
                moved=sum(x>0 for x in moved),over5=sum(x>=5 for x in moved),
                over20=sum(x>=20 for x in moved),
                median_mm=round(float(np.median(moved)),2) if moved else None,
                max_mm=max(moved,default=0.),max_rise_mm=max(r["rise_mm"] for r in runs),
                gap_mm=min(r["gap_mm"] for r in runs),
                failed=sum(not r["settled"] for r in active),
                saved=sum(row["prior"]["trigger"] and not row[k]["trigger"] for row in rows),
                added=sum(row[k]["trigger"] and not row["prior"]["trigger"] for row in rows),
                higher=sum(row[k]["peak_mm"]>row["prior"]["peak_mm"]+1. for row in rows))


def audit(panels):
    rows = [row for _,_,row in trials(panels)]
    return {k:score(rows,k) for k in rows[0]}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    print(json.dumps(audit([json.loads(p.read_bytes()) for p in args.paths]),indent=2))
