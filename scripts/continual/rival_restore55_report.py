"""CL2055. Natural replay, movement-effect audit, and deployment evidence."""
from collections import Counter
from pathlib import Path
from time import process_time

import numpy as np

from . import rival_restore55_natural as trial
from . import rival_restore55_score as first
from .rival_restore55_natural import source, live, ROOT, checked, body
from .rival_restore55_trial import ERRORS, PILOT, NEXT, pins, save

REPORT = ROOT/"natural.json"


def natural(data, seen):
    rows = data["rows"]
    groups = {
        "opening": [r for r in rows if r["branch"] == "opening"],
        "active": [r for r in rows if len(r.get("results", {})) > 1],
        "skipped": [r for r in rows if "results" not in r],
    }
    active = groups["active"]
    assert len(rows) == sum(map(len, groups.values()))
    for name in ("wait", "rejoin", "high_rejoin"):
        groups[name] = [r for r in active if r["branch"] == name]
    assert sum(len(groups[name]) for name in ("wait", "rejoin", "high_rejoin")) == len(active)
    groups["unpracticed"] = [r for r in active if tuple(r["index"]) not in seen]
    groups["revised"] = [r for r in active if r["revised"]]
    roles = live.ROLES
    smooth = first.metrics.motion(active, roles)
    result = {}
    for name in roles:
        movements = [r["results"][name] for r in active]
        initial = [r["results"]["stock"] for r in active]
        n_changed = sum(bool(np.max(abs(np.subtract(m["tape"][:r["matched"]], b["tape"][:r["matched"]]))) > 1.e-8)
                        for r, m, b in zip(active, movements, initial, strict=True))
        comparisons = {k: first.comparison(rows, name, "stock") for k, rows in groups.items()
                       if k not in ("opening", "skipped") and rows}
        comparisons.update({f"vs_{v}":first.comparison(active, name, v)
                            for v in ("simple", "unchanged", "pursue", "blind", "catch")})
        result[name] = dict(earned=np.sum([first.score(x) for x in movements], 0).tolist(),
            grades=np.sum([[g["win"] for g in x["grades"]] for x in movements], 0).tolist(),
            guard=sum(bool(x["guard"]["reason"]) for x in movements), changed=n_changed,
            motion=smooth[name], comparisons=comparisons,
            changed_legal=[r["index"]+[int(m["grades"][0]["win"])-int(b["grades"][0]["win"])]
                for r, m, b in zip(active, movements, initial, strict=True)
                if m["grades"][0]["win"] != b["grades"][0]["win"]])
    openers = [r["results"]["stock"] for r in groups["opening"]]
    return dict(cues=len(rows), counts={k:len(v) for k,v in groups.items()}, checks=data["checks"],
                cpu=data["cpu"], matched=sum(r.get("matched", 0) for r in rows),
                omitted=Counter(r["branch"] for r in groups["skipped"]),
                omitted_legal=sum(bool(r["legal"]) for r in groups["skipped"]),
                openings=np.sum([first.score(v) for v in openers], 0).tolist(),
                opening_guards=sum(bool(r["guard"]["reason"]) for r in openers), active=result,
                earlier_games_seen=len({r["index"][0] for r in active} & {r[0] for r in seen}),
                movement_games=len({r["index"][0] for r in active}))


def forecast(rows, models, limits):
    """Diagnose passive prediction on held pairs. Exclude samples after first contact."""
    stride = limits[0]
    features, labels = [], []
    for row in rows:
        t = row["meeting"]-18
        for e in ERRORS:
            pair = [row["results"][role] for role in ("stock", f"{e}_open")]
            n = min(len(r["q"]) for r in pair)
            for res in pair:
                g = res["grades"][0]
                if g["hit"]:
                    n = min(n, (round(g["approach"][0]*480)+7)//8)
            if n <= t+1:
                continue
            initial = np.array(row["initial"])
            def trajectory(r):
                return body.observations(np.array(r["q"][:n]), source.refs(
                    initial, np.array(r["tape"][:n-1]), limits), stride)
            x, y = body.difference(*map(trajectory, pair))
            features.append(x[t-1:])
            labels.append(y[t-1:])
    x, y = np.vstack(features), np.vstack(labels)
    estimates = {k: x@m.weights.T for k, m in models.items()}
    estimates["same_velocity"] = x[:, 5:10]
    estimates["no_difference"] = np.zeros_like(y)
    def stats(guess):
        err = stride*(guess-y)
        return dict(mae=float(np.mean(abs(err))), rms=float(np.sqrt(np.mean(err**2))))
    return dict(pairs=len(features), labels=len(y), errors={k:stats(v) for k,v in estimates.items()})


def audit(files, panel, limits, models):
    """Read the initial public reference only, no native dynamics required."""
    from . import rival_symmetry_match as match
    raw = checked(PILOT if panel == "earlier" else NEXT, files)
    rows = raw["rows"]
    index = {tuple(r["index"]): r for r in rows}
    for row, state, _, obs in source.frames(match, panel, files):
        if case := index.pop(tuple(row["index"]), None):
            case["initial"] = obs[0][3][:5]
            np.testing.assert_allclose(case["initial"], state["ref"][:5], atol=1.e-9, rtol=0.)
    assert not index
    return forecast(rows, models, limits)


def evaluate():
    import sys
    sys.setrecursionlimit(7800)
    files = {Path(__file__)}
    checked(first.REPORT, files)
    models = {k: m.read() for k, m in zip(("paired", "direct", "prior"), source.models(files), strict=True)}
    with np.load(source.TRAIN) as d:
        keys = set(map(tuple, d["key"]))
        limits = d["limits"]
    report = {}
    for panel, path in trial.PATHS.items():
        data = checked(path, files)
        report[panel] = dict(natural(data, keys if panel == "earlier" else set()),
                             prediction=audit(files, panel, limits, models))
    save(REPORT, dict(**report, pins=pins(files), cpu=process_time()))


if __name__ == "__main__":
    evaluate()
