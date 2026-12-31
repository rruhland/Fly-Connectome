"""CL2010. Select without opening any of the transfer drives."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_floor_hold as held, rival_floor_pilot as pilot
from . import rival_center_score as metrics
from .rival_floor_pilot import ROOT, history, native, policy, audit

PLAN = ROOT/"HELD.md"
LOCK = "9974cda20dcfd970e3033453c2912fa045c7845c13b05d71b9f32a5686fc9b1e"
DEV = ROOT/"development.json.gz"
SELECTION = ROOT/"selection.json"
ROLES = (*policy.ROLES, *held.ROLES)


def sources(files):
    assert native.pins([PLAN])[str(PLAN)] == LOCK
    files.update({Path(__file__), PLAN, Path(held.__file__), Path(metrics.__file__),
                  Path(metrics.metrics.__file__)})
    return pilot.setup(files)


def active(model, limits, roles, p, t, m):
    tape, n = pilot.tape(p, t, m)
    previous = p["obs"][t-1][2]
    result = {}
    for role in roles:
        actor = held.controller(model, limits, previous, role)
        for k in range(n):
            _, _, q, ref = p["obs"][t+k]
            if not np.array_equal(actor.issue(q, ref, tape[k]), tape[k]):
                result[role] = k
                break
    return result


def scan(court, stream, model, roles, old, known):
    changed, skipped = [], []
    for (_, _, state), p, t, m, _ in stream:
        if not m["j"] or m["trial"].get("branch") not in ("low", "wide"):
            continue
        key = (m["i"], m["p"], m["j"])
        triggered = active(model, court.limits, roles, p, t, m)
        if not triggered and key not in known:
            skipped.append(dict(index=key, branch=m["trial"]["branch"], native=audit.legal(p, m)))
            continue
        tested = tuple(k for k in triggered if k not in old.get(key, {}))
        row = pilot.grade(court, state, p, t, m, model, tested, factory=held.controller)
        results = row["results"]
        if key in old:
            prior = old.pop(key)
            assert prior["stock"] == results["stock"]
            results.update(prior)
        for k in roles:
            if k not in results:
                results[k] = results["stock"]
        for k, at in triggered.items():
            n = min(at, len(results["stock"]["q"]))
            np.testing.assert_allclose(results[k]["tape"][:n], results["stock"]["tape"][:n], atol=1.e-9)
        row.update(first=triggered)
        pilot.describe(row)
        changed.append(row)
    assert not old and known.issubset({tuple(r["index"]) for r in changed})
    return changed, skipped


def rank(rows, role):
    results = [r["results"][role] for r in rows]
    clear = [r["clearance"]["minimum"] >= 0. for r in results]
    awards = [ok and r["grades"][0]["win"] for ok, r in zip(clear, results, strict=True)]
    stable = [ok and all(g["win"] for g in r["grades"]) for ok, r in zip(clear, results, strict=True)]
    jerk = metrics.motion(rows, ["stock", role])[role]["measured"]["jerk"]
    return [int(sum(clear)), int(sum(awards)), int(sum(stable)), -jerk]


def freeze():
    files = set()
    data = metrics.trial.checked(DEV, files)
    scores = {k: rank(data["rows"], k) for k in ROLES}
    best = max(ROLES, key=scores.get)
    with SELECTION.open("x") as file:
        json.dump(dict(role=best, scores=scores, pins=native.pins(files), cpu=native.cpu()), file, indent=2)
        file.write("\n")
    print(best, scores)


def run():
    files = set()
    model = sources(files)
    original = metrics.trial.checked(pilot.PILOT, files)
    old = {tuple(r["index"]): r["results"] for r in original["rows"]}
    with native.court(files) as court:
        rows, bypass = scan(court, history.cases(files), model, ROLES, old, pilot.KNOWN)
        print(len(rows), len(bypass), court.checks, flush=True)
    native.store(DEV, files, rows=rows, skipped=bypass, checks=court.checks)


if __name__ == "__main__":
    sys.setrecursionlimit(7700)
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] == "development":
        run()
    else:
        raise ValueError(sys.argv)
