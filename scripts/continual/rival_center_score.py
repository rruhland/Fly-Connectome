"""CL2004. Count every scheduled exposure and paired change without simulation."""
from pathlib import Path
import json

import numpy as np

from . import rally_reuse_score as metrics, rival_center_diagnostic as checks
from .rival_center_diagnostic import trial, native, ROOT, pilot

OUT = ROOT/"summary.json"


def score(rows, role):
    active, deltas = 0, []
    wins, hits = [], []
    for row in rows:
        result = row["results"].get(role, row["results"]["stock"])
        active += int(role in row["results"])
        assert len(result["grades"]) == 3
        assert max(abs(np.array(result["tape"])).ravel()) <= .8
        wins.append([int(g["win"]) for g in result["grades"]])
        hits.append([int(g["hit"]) for g in result["grades"]])
        original = row["results"]["stock"]["grades"]
        before = [original[0]["win"], all(g["win"] for g in original)]
        deltas.append(np.subtract([wins[-1][0], all(wins[-1])], before))
    gains = (np.array(deltas) > 0).sum(0)
    lost = (np.array(deltas) < 0).sum(0)
    return dict(n=len(rows), used=active, hits=np.sum(hits, axis=0).tolist(),
                wins=np.sum(wins, axis=0).tolist(), stable=int(np.all(wins, axis=1).sum()),
                gained=gains.tolist(), displaced=lost.tolist())


def motion(rows, roles):
    points = {role: [] for role in roles}
    for row in rows:
        selected = [row["results"][k] for k in roles]
        n = min(47, *(len(v["q"]) for v in selected))
        for v in selected:
            g = v["grades"][0]
            if g["hit"]:
                n = min(n, (round(g["approach"][0]*480)+7)//8)
        assert n >= 4
        for k, v in zip(roles, selected, strict=True):
            pre = v.get("pre", [])
            poses = v.get("poses", [])[:-1]
            assert len(pre) == len(poses)
            points[k].append(dict(actions=pre+v["tape"][:n-1],
                                  obs=[[None, None, q] for q in poses+v["q"][:n]]))
    return {k: metrics.motion([dict(points=p)]) for k, p in points.items()}


def limits(pilot_rows, bank):
    rows = []
    for row in pilot_rows:
        z = pilot.policy.rear.code(bank, row["f"])
        positions = row["results"]["brake"]["q"]
        tick = min(round(z[10]), len(positions)-1)
        rows.append(dict(index=row["index"], target=z.tolist(), tick=tick,
                         shortfall=np.subtract(positions[tick], z[:5]).tolist()))
    return rows


def compare(data, roles):
    active = [r for r in data if len(r["results"]) > 1]
    return dict(totals={k: score(data, k) for k in roles},
                triggered={k: score(active, k) for k in roles},
                motion=motion(active, roles))


def analyze():
    files = {Path(__file__), Path(metrics.__file__)}
    records = [trial.checked(path, files) for path in (pilot.TRIAL, trial.DEV, trial.TRANSFER, checks.OUT)]
    earlier, dev, transfer, diagnostic = records
    role = trial.chosen(set())
    assert transfer["roles"] == [role]
    rows = earlier["rows"]
    active = [r for r in rows if len(r["results"]) > 1]
    assert len(active) == 7
    for a, b, c in zip(active, dev["rows"], diagnostic["rows"], strict=True):
        assert a["index"] == b["index"] == c["index"]
        assert a["results"]["stock"] == b["results"]["stock"]
    guards = [g for data in (diagnostic, dev, transfer) for r in data["rows"] for g in r["guards"].values()]
    assert not any(g["reason"] for g in guards)
    t = transfer["rows"]
    result = dict(pilot=compare(rows, list(active[0]["results"])),
                  development=compare(dev["rows"], ["stock", *trial.motion.ROLES]),
                  high=compare([r for r in t if r["panel"] == "high"], ["stock", role]),
                  joint=compare([r for r in t if r["panel"] == "joint"], ["stock", role]),
                  travel=limits(active, pilot.weights.load(files)[1][1]),
                  guard_checks=len(guards), guard_stops=sum(bool(g["reason"]) for g in guards),
                  checks=sum(r["checks"] for r in records), selected=role)
    gaps = [[g["approach"][3]-g["approach"][6] for g in d["grades"]] for d in diagnostic["rows"]]
    result["gaps_mm"] = np.round(np.array(gaps)*1000., 2).tolist()
    stages = [trial.LOCK, trial.support.META, trial.support.fit.META]
    total = sum(d["cpu"] for d in records)+sum(json.loads(p.read_bytes())["cpu"] for p in stages)
    result.update(pins=native.pins(files | set(stages)), cpu=total+native.cpu())
    return result


if __name__ == "__main__":
    report = analyze()
    with OUT.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["selected"], report["checks"], report["cpu"])
