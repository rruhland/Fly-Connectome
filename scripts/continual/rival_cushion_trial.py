"""CL2016. Repeat CL2010 changed drives, preserving the original intervention set."""
from pathlib import Path
import json
import sys

import numpy as np

from . import rival_cushion as policy, rival_floor_score as score
from .rival_floor_score import transfer, dev, metrics, native, pilot

ROOT = Path("artifacts/cl2016_rival_cushion")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "39b4288436442af9c413436475f8da9419b0e3a6e9b412d314c63b3008c9028f"
DEV = ROOT/"development.json.gz"
CHOICE = ROOT/"selection.json"


def rank(rows, role):
    results = score.stats(rows, role)
    movement = score.paired(rows, ("stock", role))
    speed = movement[role]["measured"]["rms"]/movement["stock"]["measured"]["rms"]
    return [-len(results["overlap"]), results["clear_awards"], results["clear_stable"],
            .97 <= speed <= 1.03, -movement[role]["issued"]["jerk"]]


def choice(files):
    rows = metrics.trial.checked(DEV, files)["rows"]
    scores = {k: rank(rows, k) for k in policy.ROLES}
    return dict(role=max(scores, key=scores.get), scores=scores, pins=native.pins(files))


def freeze():
    entry = choice(set())
    with CHOICE.open("x") as f:
        json.dump(dict(entry, cpu=native.cpu()), f, indent=2)
        f.write("\n")
    print(entry["role"], entry["scores"], flush=True)


def selected(files):
    used = set()
    result = choice(used)
    stored = json.loads(CHOICE.read_bytes())
    assert stored.pop("cpu") > 0 and stored == result
    files.update(used | {CHOICE})
    return stored["role"]


def trial(panel, court, model, roles, files):
    old = metrics.trial.checked(transfer.ROOT/f"{panel}.json.gz", files)
    prior = {tuple(r["index"]): r for r in old["rows"]}
    bypass = {tuple(r["index"]): r for r in old["skipped"]}
    rows, checks = [], court.checks
    for ((_, _, state), p, t, m, _), overlaps in transfer.inspect(panel, files):
        key = m["i"], m["p"], m["j"]
        if key in bypass:
            assert not overlaps and not dev.active(model, court.limits, ("rim",), p, t, m)
            bypass.pop(key)
            continue
        row = prior.pop(key)
        original = row["results"]
        row["results"] = {k: original[k] for k in ("stock", "rim")}
        fired = row["first"].get("rim")
        row["first"] = {}
        if fired is None:
            assert not overlaps and original["rim"] == original["stock"]
            row["results"].update({k: original["stock"] for k in roles})
        else:
            comparison = pilot.grade(court, state, p, t, m, model, roles, factory=policy.Lift)
            assert comparison["results"]["stock"] == original["stock"]
            row["first"]["rim"] = fired
            for k in roles:
                result = comparison["results"][k]
                np.testing.assert_allclose(result["tape"][:fired], original["stock"]["tape"][:fired],
                                           rtol=0., atol=1.e-9)
                row["first"][k] = fired
                row["results"][k] = result
        rows.append(row)
        pilot.describe(row)
    assert not prior and not bypass
    native.store(ROOT/f"{panel}.json.gz", files, rows=rows, skipped=old["skipped"],
                 known=old.get("known", sorted(pilot.KNOWN)), roles=roles, checks=court.checks-checks)


def run(panel):
    assert __debug__ and native.pins([PLAN])[str(PLAN)] == LOCK
    files = {PLAN, Path(__file__), Path(policy.__file__), Path(score.__file__), Path(transfer.__file__)}
    roles = policy.ROLES if panel == "development" else (selected(files),)
    model = policy.live.library(files)
    with native.court(files) as court:
        trial(panel, court, model, roles, files)


if __name__ == "__main__":
    sys.setrecursionlimit(7900)
    if sys.argv[1] == "freeze":
        freeze()
    elif sys.argv[1] in ("development", *transfer.PANELS):
        run(sys.argv[1])
    else:
        raise ValueError(sys.argv)
