"""CL2034. Compare acquired and updating joint movement on archived histories."""
from pathlib import Path
import gzip
import json
from time import process_time

import numpy as np

from . import rally_reuse_score as metrics
from .rival_reversal_encoder import ROOT, arm, assess, pins

DEV = ROOT / "development.json"
REPORT = ROOT / "summary.json"


def checked(path, files):
    body = path.read_bytes()
    data = json.loads(gzip.decompress(body) if path.suffix == ".gz" else body)
    assert pins(data["pins"]) == data["pins"]
    files.update([path, *map(Path, data["pins"])])
    return data


def result(row, role):
    return row["results"][row["mapping"][role]]


def motion(rows, role):
    points = []
    for r in rows:
        n = min(47, *(len(u["q"]) for u in r["results"].values()))
        for u in r["results"].values():
            g = u["grades"][0]
            if g["hit"]:
                n = min(n, (round(g["approach"][0]*480) + 7) // 8)
        assert n >= 4
        v = result(r, role)
        points.append(dict(actions=v["tape"][:n-1], obs=[[None, None, q] for q in v["q"][:n]]))
    return metrics.motion([dict(points=points)])


def successes(r, role):
    grade = result(r, role)["grades"]
    assert len(grade) == 3
    wins = [int(g["win"]) for g in grade]
    return [*wins, int(all(wins))]


def changes(rows, role, base):
    diff = np.array([np.subtract(successes(r, role), successes(r, base)) for r in rows])
    by_game = np.zeros((24, 2), int)
    for i, r in enumerate(rows):
        by_game[r["index"][0]] += diff[i, [0,3]]
    def indices(k, value):
        return [r["index"] for i, r in enumerate(rows) if diff[i, k] == value]
    return dict(gain=indices(0, 1), lost=indices(0, -1), stable_gain=indices(3, 1),
                stable_lost=indices(3, -1), net=by_game.sum(0).tolist(),
                trim=(by_game.sum(0)-by_game.max(0)).tolist(), by_game=by_game.tolist())


def report(data):
    rows = data["rows"]
    active = [r for r in rows if r["sample"]["strength"]["constant"] > 0.]
    assert len({tuple(r["index"]) for r in rows}) == len(rows)
    assert data["checks"] == 3 * sum(len(r["results"]) for r in rows)
    for r in rows:
        assert r["pending"] is None
        assert result(r, "stock")["grades"][0]["win"] == r["nominal"]
        assert set(r["mapping"]) == set(arm.ROLES)
        for u in r["results"].values():
            assert np.max(np.abs(u["tape"])) <= .8
            if u["grades"][0]["hit"] and u is not result(r, "stock"):
                assert u["grades"][0]["approach"][0]*60 > r["sample"]["tick"]
    roles = {}
    for role in arm.ROLES:
        hits = np.sum([[g["hit"] for g in result(r, role)["grades"]] for r in rows], axis=0)
        wins = np.array([successes(r, role) for r in rows])
        changed = sum(r["mapping"][role] != r["mapping"]["stock"] for r in rows)
        stops = [r["index"] for r in rows if r["guards"][r["mapping"][role]]["reason"]]
        roles[role] = dict(hits=hits.tolist(), wins=wins.sum(0).tolist(), changed=changed,
            first_five=wins[:5].sum(0).tolist(), vs_stock=changes(rows, role, "stock"), stops=stops,
            motion=motion(rows, role), motion_active=motion(active,role) if active else None)
    contrasts = {role: changes(rows, "carry", role) for role in ("frozen", "reset", "constant", "wrong", "elbow")}
    return dict(n=len(rows), active=len(active), skipped=data["skipped"], encoder=assess(rows),
                roles=roles, contrasts=contrasts, checks=data["checks"], cpu=data["cpu"])


def summary(panels):
    files = {Path(__file__), Path(metrics.__file__), Path(metrics.job.__file__)}
    cost = checked(ROOT / "prior.json", files)["cpu"]
    for part in ("earlier","next"):
        cost += checked(ROOT / f"encoder-{part}.json", files)["cpu"]
    practice = checked(ROOT / "practice.json.gz", files)
    cost += practice["cpu"]
    policy = checked(ROOT / "movement.json", files)
    experiments = {}
    for panel in panels:
        d = checked(ROOT / f"{panel}.json.gz", files)
        experiments[panel] = report(d)
        cost += d["cpu"]
    all_clear = all(not r["stops"] for p in experiments.values() for r in p["roles"].values())
    net = [p["roles"]["carry"]["vs_stock"]["net"][0] for p in experiments.values()]
    pooled = np.vstack([p["roles"]["carry"]["vs_stock"]["by_game"] for p in list(experiments.values())[:2]])
    trim = pooled.sum(0)-pooled.max(0)
    motion_ok = all(p["roles"]["carry"]["motion"]["measured"][key] <=
                    1.05*p["roles"]["stock"]["motion"]["measured"][key]
                    for p in experiments.values() for key in ("rapid_rate", "jerk"))
    transfer = net[0] > 0 and net[1] >= 0 and all_clear
    promote = bool(transfer and len(net) == 3 and net[2] >= 0 and np.all(trim > 0) and motion_ok)
    online = "carry" in experiments and all(experiments["carry"]["contrasts"][role]["net"][0] > 0
                                            for role in ("frozen", "reset"))
    return dict(panels=experiments, practice_checks=practice["checks"], practice=policy["practice"],
                selected=policy["choice"], all_clear=all_clear, costs_ok=motion_ok, pooled_trim=trim.tolist(),
                transfer_allowed=transfer, advance=promote, online_gain=online, pins=pins(files),
                cpu=cost+process_time())


if __name__ == "__main__":
    panels = ["earlier", "next"]
    if DEV.exists():
        lock = ROOT / "lock.json"
        if lock.exists():
            from . import rival_reversal_lock as gate
            gate.check(set())
            panels.append("carry")
        else:
            assert not json.loads(DEV.read_bytes())["transfer_allowed"]
    d = summary(panels)
    path = REPORT if DEV.exists() else DEV
    with path.open("x") as f:
        json.dump(d, f, indent=2, allow_nan=False)
        f.write("\n")
    for panel, result in d["panels"].items():
        print(panel, result["n"], {k:v["wins"] for k,v in result["roles"].items()})
    print(d["transfer_allowed"], d["all_clear"], d["pooled_trim"], d["costs_ok"], d["cpu"])
