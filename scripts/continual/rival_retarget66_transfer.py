"""CL2066. Grade prespecified +4 adapter and preserve the accidental +5 test."""
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import rival_retarget66_repeat as repeat
from . import rival_retarget66_reissue as reissue
from .rival_retarget66_audit import ROOT, checked, study, first, overview, lock, ROLES
from .rival_clock38_history import save

OUTPUT = ROOT/"transfer.json"
PAIR = ("fixed", "cold")


def analysis(rows, metrics):
    changed = [r for r in rows if first.activated(r, "cold")]
    scores = {k:first.changes(rows,k,"fixed") for k in ROLES}
    controls = {k:first.changes(rows,"cold",k) for k in ROLES[2:]}
    branches = {}
    for branch in ("wait", "rejoin"):
        subset = [r for r in rows if r["branch"]==branch]
        branches[branch] = dict(n=len(subset), **first.changes(subset, "cold", "fixed"))
    checks = {k:first.clearance(rows,k) for k in PAIR}
    return dict(n=len(rows), games=len({(r["panel"], r["index"][0]) for r in rows}),
                active=len(changed), active_losses=sum(1-first.score(r,"fixed")[1] for r in changed),
                roles=scores, controls=controls, branches=branches, clearance=checks,
                first_five=first.changes(rows[:5],"cold","fixed"),
                motion=metrics.motion(rows,PAIR), active_motion=metrics.motion(changed,PAIR))


def gates(record):
    diff = record["roles"]["cold"]
    motion = record["motion"]
    return dict(gain=diff["net"][1]>0, retained=not diff["lost"][1], stable=diff["net"][2]>=0,
        robust=diff["less_best"][1]>0, clear=not record["clearance"]["cold"]["negative"],
        jerk=motion["cold"]["measured"]["jerk"] <= 1.05*motion["fixed"]["measured"]["jerk"])


def update(record):
    return {k:d["less_best"][1]>0 and not d["lost"][1] for k,d in record["controls"].items()}


def panel(file, key, metrics, files):
    data = checked(file, files)
    rows = data["rows"]
    assert data["checks"] == len(rows)*3*len(ROLES)
    for i,r in enumerate(rows):
        r["panel"] = key
        assert r["before"]["cold"] == i and r["before"]["raw"] == 0
        assert r["before"]["wrong"] == max(0,i-1)
        if i==0 or rows[i-1]["index"][0] != r["index"][0]:
            assert r["before"]["reset"] == 0
        assert r["teacher"] > 4
        for role in ROLES:
            assert np.max(np.abs(first.movement(r,role)["tape"])) <= .8
    record = analysis(rows, metrics)
    record.update(checks=data["checks"], lessons=data["lessons"],
                  skipped=Counter(r["branch"] for r in data["skipped"]),
                  skipped_wins=sum(r["win"] for r in data["skipped"]),
                  matched=sum(r["matched"] for r in rows))
    return rows, record, data["cpu"]


def integrated(file, files):
    data = checked(file, files)
    report = data["report"]
    assert report["cold"] == report["cold_high"]
    assert report["cold"]["signature"]["updates"] == 51
    assert report["raw_high"]["signature"] == report["frozen_high"]["signature"]
    assert report["frozen_high"]["signature"]["updates"] == 0
    return {k:v["total"] for k,v in report.items()},data["cpu"]


def compare_timing(a, b):
    different = Counter()
    counts = Counter()
    for x,y in zip(a,b,strict=True):
        assert x["index"] == y["index"]
        assert first.movement(x,"fixed") == first.movement(y,"fixed")
        for k in ROLES:
            different[k] += int(first.movement(x,k)["tape"] != first.movement(y,k)["tape"])
            counts[k] += int(first.score(x,k) != first.score(y,k))
    return dict(changed_movements=different, changed_scores=counts)


def run():
    from . import rival_center_score as metrics
    files = {Path(__file__), Path(metrics.__file__), Path(metrics.metrics.__file__)}
    lock.verify(files)
    primary = checked(first.SUMMARY, files)
    waits = checked(ROOT/"waits.json", files)
    selected = checked(overview.SUMMARY, files)
    previous = selected["early"]["total"]["roles"]["cold"]
    costs = dict(primary=sum(primary["cpu"].values()), waits=sum(waits["cpu"].values()),
                 rise=sum(selected["cpu"].values()))
    first_try, plus5, costs["plus5"] = panel(repeat.audit.path("stride"), "stride", metrics, files)
    issue5, costs["issue5"] = integrated(reissue.OUTPUT, files)
    stride, transfer, costs["plus4"] = panel(repeat.path("stride"), "stride", metrics, files)
    issue, costs["issue4"] = integrated(ROOT/"exact-reissue.json", files)
    timing = compare_timing(first_try,stride)
    original,panels = [],{}
    for key in study.SOURCE:
        rows, record, cumulative = panel(repeat.path(key), key, metrics, files)
        original.extend(rows)
        panels[key] = record
        costs["plus4"] = max(costs["plus4"],cumulative)
    development = analysis(original, metrics)
    diff = development["roles"]["cold"]
    assert all(v==previous[k] for k,v in diff.items())
    assert development["active"] == previous["active"]
    development["against_archive"] = previous["against_archive"]
    check = gates(development)
    check.update(large=diff["net"][1]>=.2*(len(original)-development["roles"]["fixed"]["total"][1]),
                 improved=diff["net"][2]>0, archive=not previous["against_archive"]["lost"][1],
                 replications=sum(v["roles"]["cold"]["net"][1]>0 for v in panels.values())>=2)
    held = gates(transfer)
    causal = dict(development=update(development), transfer=update(transfer))
    decision = dict(development=check, transfer=held, controls=causal,
                    motor=all(check.values()) and all(held.values()),
                    learning=all(all(c.values()) for c in causal.values()))
    costs["score"] = process_time()
    summary = dict(development=development, panels=panels, transfer=transfer, unintended_plus5=plus5,
                   timing=timing, integrated=dict(plus4=issue,plus5=issue5), decision=decision,
                   cpu=costs, total_cpu=sum(costs.values()), pins=study.pins(files))
    save(OUTPUT,summary)
    print(decision, summary["total_cpu"])
    for title, record in [("development", development),("transfer", transfer),("plus5",plus5)]:
        print(title,{k:v["total"] for k,v in record["roles"].items()})
        print({k:(v["gained"],v["lost"],v["less_best"]) for k,v in record["controls"].items()})


if __name__=="__main__":
    run()
