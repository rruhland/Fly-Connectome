"""Offline reports on paired drive sweeps and image alignment accuracy."""
import argparse
import json
from pathlib import Path

import numpy as np

from .headroom_audit import repeat
from .pitch_score import assisted


def rows(panel):
    for name,case in panel["cases"].items():
        for i,r in enumerate(case["rows"]):
            yield (panel["first"],name,case["first"]+i),r["relative"]


def capability(panels):
    by_mode = {}
    for panel in panels:
        group = by_mode.setdefault(panel["study"],{})
        for key,r in rows(panel):
            if key in group:
                raise ValueError("Duplicate drive draw")
            group[key] = r
    base = by_mode["base"]
    result = {}
    for name,group in by_mode.items():
        if group.keys()!=base.keys():
            raise ValueError("Expected matching drive groups and seeds")
        delta = [int(repeat(group[k]))-int(repeat(base[k])) for k in base]
        counts = list(group.values())
        def speeds(i):
            values = [r["hits"][i]["speed"] for r in counts if len(r["hits"])>i]
            return round(1000*float(np.median(values)),1) if values else None
        result[name] = dict(attempts=len(counts),trigger=sum(bool(r["trigger"]) for r in counts),
            first_up=sum(bool(r["hits"]) and r["hits"][0]["speed"]>.01 for r in counts),
            third=sum(len(r["hits"])>=3 for r in counts),speed_mm_s=[speeds(i) for i in range(3)],
            returns=sum(bool(r["settled"]) for r in counts),repeat_return=sum(map(repeat,counts)),
            gains=delta.count(1),losses=delta.count(-1),assisted=sum(len(assisted(r)) for r in counts),
            triples=sum(len(assisted(r))>=3 for r in counts))
    return result


def errors(offsets):
    if not offsets:
        return None
    a = abs(np.asarray(offsets))
    return dict(count=len(a),mae=round(float(a.mean()),2),
                quantiles_ms=np.percentile(a,[50,90,95,100]).round(2).tolist(),
                over20=int((a>20).sum()))


def sync(panels):
    trials = [r for p in panels for _,r in rows(p) if r["trigger"]]
    result = dict(triggered=len(trials))
    for key in ("loose","sync"):
        offsets = [r[key]["delay_ms"]-r["truth_ms"] for r in trials if r.get(key)]
        result[key] = errors(offsets)
    for key in ("sync","prior_ms"):
        usable = [r for r in trials if r[key] is not None and r["approach"]
                  and r["approach"]["fall_ms"] is not None and r["hits"]]
        def residual(r):
            return r["at"]+r["approach"]["fall_ms"]-r["hits"][0]["ms"]
        result[key+"_arrival"] = dict(
            raw=errors([residual(r) for r in usable]),
            period=errors([residual(r)-1.25*r["approach"]["period_ms"] for r in usable]),
            adjusted=errors([residual(r)-(r[key]["delay_ms"] if key=="sync" else r[key])
                             for r in usable]))
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("drive","sync"))
    cli.add_argument("paths",type=Path,nargs="+")
    args = cli.parse_args()
    data = [json.loads(path.read_text()) for path in args.paths]
    report = capability if args.mode=="drive" else sync
    print(json.dumps(report(data),allow_nan=False,indent=2))
