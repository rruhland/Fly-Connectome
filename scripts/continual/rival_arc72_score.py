"""CL2072. Group physical repeats, distinguish perturbations from extra exposures."""
from pathlib import Path
from time import process_time
import gzip
import json

import numpy as np

from . import rival_arc72 as motor
from .rival_reversal_encoder import pins

ROOT = Path("artifacts/cl2072_rival_arc")
REFERENCE = ("stock", "hold", "both")
SCHEDULE = {"earlier": "a", "next": "b", "carry": "c", "stride": "d",
            "release_a": "a", "release_b": "b", "settle": "b", "high": "b"}


def examples(groups):
    return [dict(row, panel=name) for name, rows in groups.items() for row in rows]


def unique(rows, seen=None):
    known = set() if seen is None else set(seen)
    additions = []
    for r in rows:
        if r["flight"] not in known:
            additions.append(r)
            known.add(r["flight"])
    return additions


def value(row, role):
    return row["results"][row["roles"][role]]


def details(rows, role):
    result = np.array([value(r, role)["checks"] for r in rows], int)
    wins = result[:, :, 1]
    return np.column_stack((wins[:, 0], wins.sum(1), wins.min(1), result[:, 0, 0]))


def paired(rows, role, reference):
    a, b = (details(rows, k) for k in (role, reference))
    diff = a-b
    total = diff.sum(0)
    trials = np.array([[np.array(value(r, k)["checks"], int)[:, 1]
                        for k in (role, reference)] for r in rows])
    changes = trials[:, 0]-trials[:, 1]
    def listed(k, sign):
        return [[r["panel"], *r["index"]] for r, d in zip(rows, diff, strict=True)
                if d[k]*sign > 0]
    def omit(key):
        group = {}
        for r, delta in zip(rows, diff, strict=True):
            tag = key(r)
            group[tag] = group.get(tag, 0)+delta
        return (total-np.maximum(0, np.max(list(group.values()), axis=0))).tolist()
    return dict(net=total.tolist(), no_best_launch=omit(lambda r: (SCHEDULE[r["panel"]], r["index"][0])),
                no_best_panel=omit(lambda r: r["panel"]),
                shifted_gain=(changes > 0).sum(0).tolist(), shifted_loss=(changes < 0).sum(0).tolist(),
                gained=listed(0, 1), lost=listed(0, -1), robust_gained=listed(2, 1),
                robust_lost=listed(2, -1), improved=int(sum(diff[:, 1] > 0)),
                regressed=int(sum(diff[:, 1] < 0)))


def motion(rows):
    from . import rally_reuse_score as metrics
    quality = {}
    for role in REFERENCE:
        pages, checks = [], []
        for r in rows:
            n = min(r["n"], *(len(value(r, k)["q"]) for k in REFERENCE))
            assert n > 3
            y = value(r, role)
            checks.append(y["clearance"])
            pages.append(dict(actions=y["tape"][:n-1], obs=[[None, None, q] for q in y["q"][:n]]))
        quality[role] = dict(**metrics.motion([dict(points=pages)]),
                             minimum_mm=1000.*min(c["minimum"] for c in checks),
                             negative=sum(c["negative"] for c in checks),
                             truncated=sum(c["truncated"] for c in checks),
                             checked=sum(c["samples"] for c in checks))
    return quality


def score(rows):
    if not rows:
        return dict(count=0)
    shifts = {}
    totals = {}
    for role in motor.ROLES:
        shifts[role] = np.sum([np.array(value(r, role)["checks"])[:, 1] for r in rows], axis=0).tolist()
        totals[role] = details(rows, role).sum(0).tolist()
    def differences(selected):
        return {role: paired(selected, "both", role) for role in ("stock", "hold")}
    groups = {k: [r for r in rows if r["branch"] == k] for k in motor.prior.HIGH}
    current = differences(rows)
    return dict(count=len(rows), totals=totals, shifts=shifts, motion=motion(rows),
                usable=sum(r["estimate"] is not None for r in rows),
                changed=sum(r["roles"]["hold"] != r["roles"]["both"] for r in rows),
                branches={k: dict(count=len(v), delta=differences(v)) for k, v in groups.items() if v},
                comparisons=current, hold_vs_stock=paired(rows, "hold", "stock"))


def gate(report):
    if not report["count"]:
        return False
    m = report["motion"]
    if m["both"]["negative"] or m["both"]["measured"]["jerk"] > 1.05*m["stock"]["measured"]["jerk"]:
        return False
    for role, d in report["comparisons"].items():
        if (min(d["net"][:3]) < 0 or d["net"][1] <= 0
                or min(d["no_best_launch"][1], d["no_best_panel"][1]) <= 0
                or role == "stock" and d["lost"]):
            return False
    return True


def run():
    from . import rally_reuse_score as metrics
    files = {Path(__file__), Path(motor.__file__), Path(metrics.__file__), Path(pins.__code__.co_filename)}
    reports, checks, seen, pooled = {}, {}, set(), []
    cost = 0.
    for stage in ("development", "additional"):
        path = ROOT/f"{stage}.json.gz"
        files.add(path)
        with gzip.open(path) as source:
            data = json.load(source)
        assert pins(data["pins"]) == data["pins"]
        cost += data["cpu"]
        rows = examples(data["panels"])
        fresh = unique(rows, seen)
        pooled.extend(fresh)
        later = [r for r in rows if r["flight"] not in seen]
        seen.update(r["flight"] for r in rows)
        report = reports[stage] = dict(all=score(rows), distinct=score(fresh),
            new_occurrences=len(later), by_panel={p: score(examples({p: v})) for p, v in data["panels"].items()})
        checks[stage] = {k: gate(report[k]) for k in ("all", "distinct")}
        print(stage, len(rows), len(fresh), report["all"]["totals"], report["distinct"].get("totals"))
    with (ROOT/"summary.json").open("x") as fp:
        json.dump(dict(panels=reports, checks=checks, distinct_combined=score(pooled),
                       columns=["nominal", "all_wins", "all_seven", "touch"],
                       shifts=data["grades"], cpu=cost+process_time(), pins=pins(files)),
                  fp, indent=2, allow_nan=False)
        fp.write("\n")
    print(checks)


if __name__ == "__main__":
    run()
