"""CL2025. Grade ordinary retention and high rescues at fixed physical prefixes."""
import json
from pathlib import Path

import numpy as np

from . import rival_crossing_trial as run, rival_reserve_score as counts
from .rival_crossing_trial import trial, check, native, ROOT, ROLES

OUT = ROOT/"summary.json"


def totals(rows):
    return {k: counts.compare(rows, k) for k in ROLES} if rows else {}


def summarize(data):
    rows, bypass = data["rows"], data["bypass"]
    assert all(trial.arm.warning(r["packet"], r["hint"]) for r in rows)
    assert not any(trial.arm.warning(r["packet"], r["hint"]) for r in bypass)
    for r in rows:
        assert r["eligible"] == trial.arm.late.enabled(r["f"], r["branch"])
        assert list(trial.scores(r["results"], "stock")[2:0:-1]) == r["original"]
        for k in ROLES:
            record = r["results"][k]
            if "tape" in record:
                assert np.max(np.abs(record["tape"])) <= .8 and len(record["grades"]) == 3
            assert np.max(np.abs(record["pre"])) <= .8
    paired = [r for r in rows if all("q" in r["results"][k] for k in ROLES)]
    groups = {}
    for r in rows:
        game = r["index"][0]
        groups[game] = groups.get(game, 0) + trial.scores(r["results"], "direct")[1]-int(r["original"][1])
    early = {}
    for turn in (1, 2):
        eligible = [r for r in rows if r["index"][2] == turn]
        same = [r for r in bypass if r["index"][2] == turn]
        early[turn+1] = dict(n=len(eligible) + len(same), active=len(eligible),
                             unchanged_wins=sum(r["original"][1] for r in same), totals=totals(eligible))
    return dict(n=len(rows)+len(bypass), active=len(rows), unchanged_wins=sum(r["original"][1] for r in bypass),
                totals=totals(rows), high=totals([r for r in rows if r["eligible"]]),
                other=totals([r for r in rows if not r["eligible"]]), early=early,
                motion=counts.stats.motion(paired, ROLES), pairs=len(paired), changes=groups)


def analyze():
    files = {Path(m.__file__) for m in (run, counts, counts.stats, counts.stats.metrics)}
    files.add(Path(__file__))
    results, gains = {}, []
    checks = 0
    cpu = 0.
    passed = True
    for key, threshold in [("development", 2), ("transfer", 1)]:
        data = check.trial.checked(ROOT/f"{key}.json.gz", files)
        checks += data["checks"]
        cpu += data["cpu"]
        r = results[key] = summarize(data)
        gains.extend(r["changes"].values())
        x, y = (r["totals"][k] for k in ("direct", "stock"))
        a, b = (r["motion"][k]["measured"] for k in ("direct", "stock"))
        passed &= (not x["displaced"] and not x["stops"] and x["legal"]-y["legal"] >= threshold
                   and x["stable"]-y["stable"] >= threshold and a["jerk"] <= b["jerk"]
                   and a["rapid_rate"] <= b["rapid_rate"])
    trimmed = sum(gains)-max(gains)
    return dict(**results, trimmed=trimmed, passes=passed and trimmed > 0,
                checks=checks, pins=native.pins(files), cpu=cpu+native.cpu())


if __name__ == "__main__":
    report = analyze()
    with OUT.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["checks"], report["cpu"], report["passes"])
