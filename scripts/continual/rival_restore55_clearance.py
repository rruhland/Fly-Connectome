"""CL2055. Keep the exploratory proportional-withdrawal evidence separate."""
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import rival_restore55_check as audit, rival_restore55_score as grades
from .rival_restore55_data import checked, pins, save, ROOT

REPORT = ROOT/"comparison.json"
PANELS = ("earlier", "next", "carry")


def score(data):
    rows = data["rows"]
    omitted = data["other"]
    assert all(r["branch"] in ("rejoin", "high_rejoin") for r in rows)
    motion = grades.metrics.motion(rows, audit.ROLES)
    result = {}
    for name in audit.ROLES:
        cases = [r["results"][name] for r in rows]
        clear = [r["clearance"] for r in cases]
        result[name] = dict(earned=np.sum([grades.score(r) for r in cases], 0).tolist(),
            per_height=np.sum([[g["win"] for g in r["grades"]] for r in cases], 0).tolist(),
            motion=motion[name], minimum=min(c["minimum"] for c in clear),
            samples=sum(c["samples"] for c in clear), negative=sum(c["negative"] for c in clear),
            truncated=[r["index"] for r in rows if r["results"][name]["clearance"]["truncated"]])
    return dict(cpu=data["cpu"], checks=data["checks"], active=len(rows), variants=result,
                matched=sum(r["count"] for r in rows), comparison=grades.comparison(rows, "simple", "stock"),
                entry=Counter(r["branch"] for r in rows), outside=Counter(r["branch"] for r in omitted),
                outside_legal=sum(bool(r["win"]) for r in omitted),
                wait_gap=max(r["gap"] for r in omitted if r["branch"] == "wait"),
                games=len({r["index"][0] for r in rows}))


def report():
    files = {Path(__file__)}
    output = {}
    for panel in PANELS:
        evidence = checked(ROOT/f"compare-{panel}.json.gz", files)
        stats = score(evidence)
        if panel != "carry":
            original = checked(audit.ordinary.PATHS[panel], files)
            waits = [r["results"] for r in original["rows"] if r["branch"] == "wait"]
            stats["wait_rate"] = float(max(np.abs(np.subtract(x["simple"]["tape"],
                                                               x["stock"]["tape"])).max() for x in waits))
        output[panel] = stats
    save(REPORT, dict(**output, pins=pins(files), cpu=process_time()))


if __name__ == "__main__":
    report()
