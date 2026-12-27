"""CL1904. Offline format test. Views and public pitch samples only."""
from pathlib import Path
from statistics import median
import gzip
import json
import numpy as np

from . import shaft_clock_score as audit, shaft_clock_review as tool
from .shaft_clock_score import ROOT


def export(film):
    views, enc = audit.observed(film)
    active = next((v["gate"]["read"] for v in views if v["gate"]["verified"]), None)
    if active is None:
        return
    radius = median([d["face"][2] for d in views if d["face"]][:5])
    record = dict(version=3, summary=dict(demo=False), active=active, survey=dict(blade=[320.,300.,radius]),
                  samples=[], marks=[], exchanges=[])
    for t,q in enc:
        record["exchanges"].append(dict(sampled=t, q=np.deg2rad([0., *q, 0.]).tolist()))
    for v in views:
        g = v["gate"]
        record["samples"].append(dict(sampled=g["read"], stamp=g["stamp"]))
        record["marks"].append([v["face"][:2] if v["face"] else None, v["ball"], None])
    return record


def main():
    archive = json.loads(gzip.decompress(audit.RESULT.read_bytes()))
    entries = []
    for r in archive["fresh"]:
        i = r["seed"]-190401
        path = audit.pair("fresh", i)[int(r["reaction"])]
        example = export(audit.load(path, [])[0])
        entry = dict(seed=r["seed"], reaction=r["reaction"])
        entries.append(entry)
        if example is None:
            entry["state"] = "No activation"
            continue
        info = tool.review(example)
        entry.update(info)
        if i == 0 and r["reaction"]:
            audit.save(ROOT/"example.json", example)
        if info["state"] != "Available":
            continue
        s = r["early"]["later"]
        if info["downward_residual_mm"]["current"] is not None:
            entry.update(change_ms=info["apparent_ms"]-1000*s["offsets"]["current"],
                         error_ms=info["apparent_ms"]-1000*s["age"],
                         flagged=info["downward_residual_mm"]["current"]>=1.,
                         old=s["residual"]["current"]>=1.)
    audit.save(ROOT/"export.json", entries)


if __name__=="__main__":
    main()
