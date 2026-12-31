"""CL2066. Score each acquired motor and the effect of further optical updates."""
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import rival_retarget66_read as study
from . import rival_retarget66_trial as trial
from .rival_retarget66_read import ROOT, ROLES, pins
from .rival_clock38_history import checked, save

SUMMARY = ROOT/"summary.json"


def movement(row, name):
    return row["results"][row["roles"][name]]


def score(row, role):
    grades = movement(row, role)["grades"]
    assert len(grades) == 3 and all(g["hit"] or not g["win"] for g in grades)
    return [int(grades[0]["hit"]), int(grades[0]["win"]), int(all(g["win"] for g in grades))]


def changes(rows, role, reference):
    a = np.array([score(r, role) for r in rows])
    b = np.array([score(r, reference) for r in rows])
    diff = a-b
    games = sorted({(r["panel"], r["index"][0]) for r in rows})
    by = np.array([sum(x for x,r in zip(diff, rows) if (r["panel"], r["index"][0])==game)
                   for game in games])
    removable = np.maximum(0, by.max(0))
    def events(k, sign):
        return [[r["panel"], *r["index"]] for r, d in zip(rows, diff) if d[k] == sign]
    return dict(total=a.sum(0).tolist(), gained=(diff>0).sum(0).tolist(),
                lost=(diff<0).sum(0).tolist(), net=diff.sum(0).tolist(),
                less_best=(diff.sum(0)-removable).tolist(),
                saved=events(1, 1), displaced=events(1, -1),
                stable_saved=events(2, 1), stable_displaced=events(2, -1))


def activated(r, role):
    x = movement(r, role)
    y = movement(r, "fixed")
    return np.max(abs(np.subtract(x["tape"][:r["horizon"]], y["tape"][:r["horizon"]]))) > 1.e-10


def clearance(rows, name):
    values = [movement(r, name)["clearance"] for r in rows]
    return dict(samples=sum(v["samples"] for v in values), minimum=min(v["minimum"] for v in values),
                negative=sum(v["negative"] for v in values), truncated=sum(v["truncated"] for v in values))


def describe(rows, metrics):
    report = {}
    for k in ROLES:
        changed = [r for r in rows if activated(r, k)]
        report[k] = dict(**changes(rows, k, "fixed"), active=len(changed),
                         net_first_five=changes(rows[:5], k, "fixed")["net"],
                         from_losses=sum(1-score(r, "fixed")[1] for r in changed),
                         against_archive=changes(rows, k, "archive"))
    pair = ("fixed", "carry")
    def motion(group):
        if not group:
            return None
        examples = [dict(results={k:movement(r, k) for k in pair}) for r in group]
        return metrics.motion(examples, pair)
    audit = {k:clearance(rows, k) for k in pair}
    contrasts = {k:changes(rows, "carry", k) for k in ("frozen", "cold", "raw", "standard", "timing")}
    compare = {k:changes([r for r in rows if r["branch"] == k], "carry", "fixed")
               for k in ("wait", "rejoin")}
    scope = dict(n=len(rows), games=len({(r["panel"], r["index"][0]) for r in rows}),
                 selected=Counter(r["branch"] for r in rows))
    return dict(**scope, roles=report, motion=motion(rows), groups=compare, controls=contrasts,
                changed_motion=motion([r for r in rows if activated(r, "carry")]), clearance=audit)


def gate(result, panels, prediction):
    a, b = (result["roles"][k] for k in ("carry", "fixed"))
    checks = dict(forecast=prediction,
                  large=a["net"][1] >= .2*(result["n"]-b["total"][1]),
                  retain=not (a["lost"][1] or a["against_archive"]["lost"][1]),
                  replicated=sum(v["roles"]["carry"]["net"][1]>0 for v in panels.values())>=2,
                  stable=a["net"][2]>0, robust=a["less_best"][1]>0,
                  clear=not result["clearance"]["carry"]["negative"])
    motion = result["motion"]
    checks["jerk"] = motion["carry"]["measured"]["jerk"] <= 1.05*motion["fixed"]["measured"]["jerk"]
    update = all(result["controls"][k]["less_best"][1]>0 and not result["controls"][k]["lost"][1]
                 for k in ("frozen", "raw"))
    return dict(checks=checks, pass_motor=all(checks.values()), update=update)


def analyze():
    from . import rival_center_score as metrics
    files = {Path(__file__), Path(metrics.__file__), Path(metrics.metrics.__file__)}
    readings = checked(study.EVIDENCE, files)
    groups, panels, clocks = [], {}, {}
    clocks["reading"] = readings["cpu"]
    clocks["optical"] = checked(ROOT/"optical.json", files)["cpu"]
    for panel in study.SOURCE:
        data = checked(trial.path(panel), files)
        rows = data["rows"]
        clocks[panel] = data["cpu"]
        assert data["checks"] == sum(len(r["results"])*3 for r in rows)
        late = Counter()
        for r, sample in zip(rows, readings["panels"][panel], strict=True):
            assert r["index"] == sample["index"] and r["branch"] == sample["branch"]
            r["panel"] = panel
            assert sample["original_win"] == bool(score(r, "archive")[1])
            for name in ROLES:
                v = movement(r, name)
                assert np.max(np.abs(v["tape"])) <= .8
                g = v["grades"][0]
                if sample["observed"] is not None and g["hit"] and g["approach"][0]*60. <= sample["observed"]:
                    late[name] += 1
        panels[panel] = dict(**describe(rows, metrics), late_updates=late,
               skipped=Counter(r["branch"] for r in data["skipped"]),
               skipped_wins=sum(r["win"] for r in data["skipped"]),
               checks=data["checks"], matched=sum(r["matched"] for r in rows))
        groups.extend(rows)
    total = describe(groups, metrics)
    decision = gate(total, panels, readings["pass_forecast"])
    clocks["score"] = process_time()
    save(SUMMARY, dict(panels=panels, total=total, decision=decision, cpu=clocks,
                       predictions=readings["combined"], pins=pins(files)))
    print(decision, clocks)
    for name, data in [*panels.items(), ("total", total)]:
        print(name, {k:(r["total"],r["gained"][1],r["lost"][1]) for k,r in data["roles"].items()})


if __name__ == "__main__":
    analyze()
