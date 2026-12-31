"""CL2117. Count local gains, losses, shared prefixes and arm motion."""
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

from . import rally_reuse_score as smooth
from . import rally_shift82_trial as store

ROOT = Path("artifacts/cl2117_low_return")


def win(row, role, stable=False):
    return all(g["win"] for g in row["results"][role]["grades"][:3 if stable else 1])


def change(rows, role, stable=False):
    gained, displaced = [], []
    by_game = Counter()
    for row in rows:
        d = int(win(row, role, stable)) - int(win(row, "archive", stable))
        if d:
            by_game[tuple(row["index"][:2])] += d
            (gained if d > 0 else displaced).append(row["index"])
    net = len(gained) - len(displaced)
    return dict(gained=gained, displaced=displaced, net=net,
                trimmed=net-max(0, max(by_game.values(), default=0)))


def approach(row, role):
    end = row["end"]
    for name in {"archive", role}:
        result = row["results"][name]
        end = min(end, len(result["q"]))
        g = result["grades"][0]
        if g["hit"]:
            end = min(end, (round(480*g["approach"][0])+7)//8)
    assert end > 4
    return {name: dict(actions=r["tape"][:end-1], obs=[[0, 0, q] for q in r["q"][:end]])
            for name, r in row["results"].items() if name in {"archive", role}}


def describe(rows, role, detail=False):
    outcomes = [r["results"][role] for r in rows]
    grades = [o["grades"][0] for o in outcomes]
    limits = [o["clearance"] for o in outcomes]
    metrics = dict(n=len(rows), hits=sum(g["hit"] for g in grades),
                   uses=sum(r["issued"][role]["use"] for r in rows) if role != "archive" else 0,
                   wins=sum(g["win"] for g in grades), stable=sum(win(r, role, True) for r in rows),
                   gains=change(rows, role), robust=change(rows, role, True),
                   overlap=[r["index"] for r, m in zip(rows, limits, strict=True) if m["negative"]],
                   checked=sum(m["samples"] for m in limits), minimum=min(m["minimum"] for m in limits),
                   truncated=sum(m["truncated"] for m in limits),
                   reissued=sum(r["issued"][role]["checked"] if role != "archive" else r["checked"]
                                for r in rows))
    if detail:
        velocities = []
        for g in grades:
            if not g["win"]:
                continue
            vx, vy, vz = g["exit"][2:5]
            velocities.append([vx, vy, vz, np.degrees(np.arctan2(vx, vy)), g["exit"][8]*1000.,
                               *g["landing"][:2]])
        metrics["quantiles"] = np.percentile(velocities, [10, 50, 90], axis=0) if velocities else None
        if role != "archive":
            paired = [approach(r, role) for r in rows]
            metrics["motion"] = {k: smooth.motion([dict(points=[p[k] for p in paired])])
                                 for k in ("archive", role)}
    return metrics


def unique(rows):
    first = {}
    for row in rows:
        first.setdefault(row["prefix"], row)
    return list(first.values())


def adapter(rows, path):
    data = json.loads(path.read_bytes())
    assert data["pins"] == store.history.pins(data["pins"])
    expected = {tuple(r["index"]): r for r in rows if r["index"][0].startswith("cl2100-")
                and not r["index"][0].endswith("reference")}
    total = len(expected)
    uses = 0
    for game in data["games"]:
        for event in game["proposals"]:
            row = expected.pop(tuple(game["index"]+event["index"]))
            assert event["use"] == row["issued"]["low"]["use"]
            np.testing.assert_allclose(event["height"], row["height"], atol=1.e-10, rtol=0.)
            np.testing.assert_allclose(event["command"], row["results"]["low"]["tape"][4],
                                       atol=1.e-9, rtol=0.)
            uses += event["use"]
    assert not expected
    return dict(matched=total, used=uses, reads=sum(g["count"] for g in data["games"]))


def score(panel):
    assert panel in ("development", "transfer")
    src = ROOT/f"{panel}.json.gz"
    data = store.history.read(src)
    assert data["pins"] == store.history.pins(data["pins"])
    rows = data["rows"]
    assert data["checks"] == 3*sum(len(r["results"]) for r in rows)
    groups = dict(all=rows, distinct=unique(rows),
                  early=[r for r in rows if r["index"][2] == 0 and r["index"][3] <= 2])
    for name in sorted({r["index"][0] for r in rows}):
        groups[name] = [r for r in rows if r["index"][0] == name]
    scores = {}
    for label, section in groups.items():
        scores[label] = {}
        if not section:
            continue
        for name in section[0]["results"]:
            stats = describe(section, name, label == "all")
            scores[label][name] = stats
            print(label, name, len(section), stats["wins"], stats["stable"],
                  len(stats["gains"]["gained"]), len(stats["gains"]["displaced"]),
                  len(stats["overlap"]), round(stats["minimum"]*1e3, 2))
    paths = {src, Path(__file__), Path(smooth.__file__), Path(store.__file__), Path(store.history.__file__)}
    matched = None
    if panel == "development":
        path = ROOT/"adapter.json"
        paths.add(path)
        matched = adapter(rows, path)
    store.save(ROOT/f"{panel}.json", paths, checks=data["checks"], groups=scores,
               replay_cpu=data["cpu"], adapter=matched)


if __name__ == "__main__":
    score(sys.argv[1])
