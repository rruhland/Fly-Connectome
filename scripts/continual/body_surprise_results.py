"""Score movement, not just the preceding forecast, on the new panel."""
import argparse
import gzip
import json

import numpy as np

from . import body_practice_score as earlier
from .body_surprise_trials import ROOT, check
from .body_surprise_score import windows


def analyze(rows, roles):
    u, q, y, goal = (np.asarray([r[k] for r in rows]) for k in ("u", "q", "actual", "target"))
    np.testing.assert_array_equal(np.floor(y+.5), q)
    n = roles.index("full")
    errs = abs(q[:, 1:]-goal[:, 1:, None]).mean(-1)
    periods = dict(full=errs.mean(1), early=errs[:, :5].mean(1), active=errs[:, :16].mean(1),
                   hold=errs[:, 16:].mean(1), final=errs[:, -1])
    changed = np.any(u != u[:, :, n, None], axis=-1)
    desired = np.diff(goal, axis=1)[:, :, None]
    issued = np.concatenate([np.zeros_like(u[:, :1]), u.cumsum(1)], axis=1)
    signals = dict(issued=earlier.signal(issued, desired), measured=earlier.signal(y, desired))
    for key, position in (("issued", issued), ("measured", y)):
        signals[key]["late"] = abs(np.diff(position[:, 19:], axis=1)).sum(1).max(-1)
    hits = periods["full"] <= 2.+1.e-9
    result = {}
    index = {id(r): j for j, r in enumerate(rows)}
    for name, group in windows(rows).items():
        mask = np.array([index[id(r)] for r in group])
        ids = np.array([r["group"] for r in group])
        metrics = {k: z[mask].mean(0) for k, z in periods.items()}
        paired = earlier.differences(periods["full"][mask], ids, n)
        summary = {}
        for j, key in enumerate(roles):
            earned, base = hits[mask, n], hits[mask, j]
            d = dict(**{k: v[j] for k, v in metrics.items()},
                     **{k: v[j] for k, v in paired.items()},
                     movements=len(mask), hit=base.sum(), gained=(earned & ~base).sum(),
                     displaced=(~earned & base).sum(),
                     changed=changed[mask, :, j].any(1).sum(),
                     first_change=changed[mask, 0, j].sum(),
                     extra_writes=(u[mask, 17:, j] != 0).any((1, 2)).sum())
            for label, measures in signals.items():
                d[label] = {}
                for measure, z in measures.items():
                    reduce = np.sum if measure in ("rapid", "turns", "silent") else np.mean
                    d[label][measure] = reduce(z[mask, j])
                d[label]["worst_travel"] = np.max(measures["travel"][mask, j])
            summary[key] = d
        result[name] = summary
    return result


def gates(stats):
    c = stats["combined"]
    checks = {}
    for scope, key, factor in (("repeat", "raw", .9), ("repeat", "reset", .9),
                               ("restored", "latest", 1.), ("repeat", "endpoint", 1.),
                               ("all", "frozen", 1.)):
        x = c[scope]
        checks[f"{scope}_{key}"] = x["full"]["full"] < factor*x[key]["full"] and x[key]["omit"] > 0.
    checks["first_change"] = c["switch"]["full"]["full"] <= c["switch"]["reset"]["full"]
    for name in ("ordinary", "delayed"):
        checks[name] = stats[name]["all"]["full"]["full"] <= .25
    reverse = stats["reversed"]["all"]
    checks["sign_change"] = reverse["full"]["full"] <= reverse["raw"]["full"]
    for label in ("issued", "measured"):
        a, b = [c["all"][role][label] for role in ("full", "raw")]
        checks[label+"_speed"] = abs(a["speed"]/b["speed"]-1.) <= .05
        for outcome in ("rapid", "jerk"):
            checks[label+"_"+outcome] = a[outcome] <= b[outcome]
    checks["travel"] = c["all"]["full"]["measured"]["travel"] <= c["all"]["raw"]["measured"]["travel"]
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    data = json.loads(gzip.decompress((ROOT/"play.json.gz").read_bytes()))
    report = {key: analyze(rows, data["roles"]) for key, rows in data["panels"].items()}
    decision = gates(report)
    print(decision)
    check("movement.json", dict(stats=report, decision=decision, overlaps=data["overlaps"]), args.record)


if __name__ == "__main__":
    main()
