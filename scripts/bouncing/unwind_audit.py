"""Offline contact and recovery scores for matched unloading panels."""
import argparse
import json
from pathlib import Path

import numpy as np

from .leverage_audit import report as repeats
from .pitch_score import assisted
from .residual_score import divergence


def triple(row):
    return int(bool(row["settled"]) and len(assisted(row))>=3)


def compare(panels,role,control):
    gains = losses = before = early = transfer = 0
    groups = []
    for panel in panels:
        for case in panel["cases"].values():
            net = 0
            for i,row in enumerate(case["rows"]):
                a,b = row[role],row[control]
                diff = triple(a)-triple(b)
                gains += diff>0
                losses += diff<0
                net += diff
                if i<2:
                    early += diff
                if panel["transfer"]:
                    transfer += diff
                first = divergence(a,b)
                if first is not None and b["hits"] and first<b["hits"][0]["ms"]:
                    before += diff
            groups.append(net)
    return dict(gained=gains,lost=losses,before=before,early=early,changed=transfer,
                without_best=sum(groups)-max(groups))


def report(panels):
    results = repeats(panels)
    for k,stats in results.items():
        rows = [r[k] for panel in panels for case in panel["cases"].values() for r in case["rows"]]
        stats.update(triple_return=sum(map(triple,rows)),
                     edge=sum(r["end"]=="edge" for r in rows),
                     early_edge=sum(r["end"]=="edge" and len(r["hits"])<3 for r in rows),
                     used=sum(bool(r.get("changes")) for r in rows))
        if k!="prior":
            stats["triple_vs_prior"] = compare(panels,k,"prior")
        for j,key in enumerate(("first","second","third")):
            hits = [r["hits"][j] for r in rows if len(r["hits"])>j]
            stats[key] = dict(n=len(hits),inner=sum(h["radial"]<=40 for h in hits))
            if hits:
                for field in ("speed","tilt","rise","radial"):
                    stats[key][field] = round(float(np.median([h[field] for h in hits])),4)
    return results


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    panels = [json.loads(path.read_text()) for path in args.paths]
    print(json.dumps(report(panels),indent=2,allow_nan=False))
