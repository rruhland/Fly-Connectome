"""CL2006. Preserve false warnings, guard stops and displaced prior awards."""
from pathlib import Path
import json

import numpy as np

from . import rival_reserve_trial as trial, rival_reserve_fallback as fallback
from . import rival_center_score as stats
from .rival_reserve_trial import ROOT, native, check

OUT = ROOT/"summary.json"


def compare(rows, role):
    base, treatment = [np.array([trial.scores(r["results"], k) for r in rows])
                       for k in ("stock", role)]
    delta = treatment-base
    changes = {"gains": [], "displaced": []}
    for r, change in zip(rows, delta[:, 1], strict=True):
        if change:
            changes["gains" if change > 0 else "displaced"].append(r["index"])
    stable, legal, hit = treatment.sum(0)
    return dict(active=len(rows), stable=int(stable), legal=int(legal), hit=int(hit),
                stable_gains=int((delta[:, 0] > 0).sum()), stable_losses=int((delta[:, 0] < 0).sum()),
                stops=sum(bool(r["results"][role]["guard"]["reason"]) for r in rows), **changes)


def summarize(data, extra):
    extended = {tuple(r["index"]): r["result"] for r in extra["rows"]}
    rows = data["rows"]
    for r in rows:
        result = r["results"]
        assert trial.arm.warning(r["packet"], r["hint"])
        assert r["eligible"] == trial.arm.late.enabled(r["f"], r["branch"])
        assert tuple(r["original"]) == tuple(bool(k) for k in trial.scores(result, "stock")[2:0:-1])
        result["continued"] = result["fast"] if r["eligible"] else extended.pop(tuple(r["index"]))
        for response in result.values():
            assert max(abs(np.asarray(response["pre"])).ravel()) <= .8
            if "tape" in response:
                assert max(abs(np.asarray(response["tape"])).ravel()) <= .8
                assert len(response["grades"]) == 3
    unchanged = data["bypass"]
    assert not extended and not any(trial.arm.warning(r["packet"], r["hint"]) for r in unchanged)
    roles = ("stock", "late", *data["roles"], "continued")
    paired = [r for r in rows if all("q" in r["results"][k] for k in roles)]
    eligible = [r for r in rows if r["eligible"]]
    false = [r for r in rows if not r["eligible"]]
    return dict(n=len(rows)+len(unchanged), triggered=len(rows), bypass_wins=sum(r["original"][1] for r in unchanged),
                missed_warnings=sum(r["eligible"] for r in unchanged), targets=len(eligible),
                unneeded=len(false), totals={k: compare(rows, k) for k in roles},
                eligible={k: compare(eligible, k) for k in roles}, other={k: compare(false, k) for k in roles},
                motion=stats.motion(paired, roles), motion_pairs=len(paired))


def analyze():
    files = {Path(__file__), Path(stats.__file__), Path(stats.metrics.__file__)}
    result = dict(role=trial.selected(files))
    total_cpu = sum(json.loads(p.read_bytes())["cpu"] for p in (trial.fit.META, trial.LOCK))
    count = 0
    for transfer, panel in ((False, "development"), (True, "transfer")):
        data = check.trial.checked(trial.TRANSFER if transfer else trial.PRACTICE, files)
        extra = check.trial.checked(fallback.path(transfer), files)
        total_cpu += data["cpu"]+extra["cpu"]
        count += data["checks"]+extra["checks"]+extra.get("earlier_checks", 0)
        result[panel] = summarize(data, extra)
    result.update(checks=count, pins=native.pins(files), cpu=total_cpu+native.cpu())
    return result


if __name__ == "__main__":
    report = analyze()
    with OUT.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["role"], report["checks"], report["cpu"])
