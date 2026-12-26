"""CL1483. Offline paired grading and independent response reconstruction."""
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import drop_bridge as trial, hold_forecast as desk, motion_quality as motion

ROOT = trial.ROOT
ROLES = ("frozen", *trial.ROLES)
PRIOR = Path("artifacts/cl952_body_recheck/priors.json")
PARENT = Path("artifacts/cl1442_renew_motion/results.json")


def design(issued):
    """Use each reference only for future response predictions."""
    du = np.diff(issued, axis=0, prepend=0)[:-1]
    x = np.zeros((len(du), 3, 24))
    for lag in range(min(8, len(du))):
        for axis in range(3):
            x[lag:, axis, 8*axis+lag] = du[:len(du)-lag, axis]
    return x.reshape(-1, 24)


def dense(issued, measured, prior):
    x = design(issued)
    y = np.diff(measured, axis=0).ravel()
    precision = np.linalg.inv(prior["P"])
    w = np.linalg.solve(precision + x.T @ x, precision @ prior["mean"] + x.T @ y)
    return w.reshape(3, 8)


def estimate_error(row, weights):
    tr = [t for t in row["trace"] if t["started"]][:7]
    assert len(tr) == 7 and not any(t["stopped"] for t in tr[:-1])
    u = np.array([t["issued"][1:4] for t in tr]) - row["prefix"]["origin"][1:4]
    y = np.diff([t["encoder"] for t in tr], axis=0)
    pred = (design(u) @ np.ravel(weights)).reshape(-1, 3)
    return (abs(pred-y).mean(axis=0)/trial.STEP).tolist()


def powered(contacts, mm=45):
    hits = 0
    for item in contacts[1:]:
        if item["speed"] <= .05 or item["rise"] < mm/1000:
            break
        hits += 1
    return hits


def divergence(a, b):
    for k in ("seed", "prefix", "warm", "idle", "x", "cue", "estimate", "release_z",
              "angle", "level", "mode", "sign", "delay_ms", "material_prior"):
        assert a[k] == b[k], k
    for i, (x, y) in enumerate(zip(a["trace"], b["trace"], strict=True)):
        assert x["obs"] == y["obs"] and x["encoder"] == y["encoder"]
        if x["issued"] != y["issued"]:
            assert x["choice"] and y["choice"]
            return dict(index=i, tick=x["i"], offset=np.rint(
                np.subtract(x["issued"], y["issued"])/trial.STEP).astype(int).tolist())
    assert a["contacts"] == b["contacts"] and a["end"] == b["end"]
    return None


def movement(rows):
    def active(row):
        return {i for i, t in enumerate(row["trace"]) if t["started"] and not t["stopped"]}
    common = sorted(set.intersection(*(active(r) for r in rows.values())))
    assert common == list(range(common[0], common[-1]+1)) and common[0] > 0
    result = {}
    for role, row in rows.items():
        s = row["trace"][common[0]-1:common[-1]+1]
        result[role] = {k: motion.score(np.arange(len(s))/30, [v[k] for v in s],
                                       motion.AXES)["arm"] for k in ("issued", "measured")}
    return result


def compare(a, b):
    delta = np.subtract(a, b)
    return dict(delta=delta.tolist(), gains=np.flatnonzero(delta > 0).tolist(),
                losses=np.flatnonzero(delta < 0).tolist(), omit=int(delta.sum()-delta.max()),
                passed=bool(delta.sum() > delta.max() and delta.min() >= 0))


def summary(items):
    result = {}
    for role in ROLES:
        block = [r["observed"][role] for r in items]
        runs = [v["run"] for v in block]
        result[role] = dict(hits=sum(runs), runs=runs, median=float(np.median(runs)),
                            reached=[sum(n >= j for n in runs) for j in (1, 2, 3, 4, 8)],
                            thresholds=np.sum([v["thresholds"] for v in block], axis=0).tolist(),
                            missed=sum(not v["active"] for v in block),
                            count_mae=float(np.mean([v["count_mae"] for v in block])))
        for kind in ("issued", "measured"):
            q = [v["motion"][kind] for v in block]
            result[role][kind] = dict(path=sum(v["path_deg"] for v in q),
                                      turns=sum(v["reversals"] for v in q),
                                      jerk=float(np.median([v["jerk_per_speed"] for v in q])),
                                      speed=float(np.median([v["speed"] for v in q])))
    comparator = {k: compare(result["table"]["runs"], result[k]["runs"])
                  for k in ROLES if k != "table"}
    return dict(groups=result, contrasts=comparator, passed=all(v["passed"] for v in comparator.values()))


def trajectories(g):
    rows = dict(frozen=trial.original(g))
    for role in trial.ROLES:
        rows[role], = trial.read(ROOT / f"{role}-{g}.json.gz")
    return rows


def analyze():
    protocol = ROOT/"PROTOCOL.md"
    assert trial.digest(protocol) == trial.LOCK
    files = [protocol, Path(desk.__file__), ROOT/"calibration.json", ROOT/"cost.jsonl", Path(__file__), Path(trial.__file__),
             Path("tests/test_drop_bridge.py"), Path(motion.__file__), PRIOR, PARENT, *trial.DONORS]
    parent = json.loads(PARENT.read_text())["pins"]
    files.extend(Path(name) for name in parent if name.startswith("scripts/"))
    files.extend([Path("scripts/continual/renew_motion_score.py"),
                  Path("scripts/continual/session_play.cjs"), Path("scripts/continual/elbow_actuator.cjs"),
                  Path("scripts/continual/arm_profile.py"), Path("scripts/continual/cross_axis.py"),
                  Path("artifacts/cl696_desk_response/results.json"),
                  Path("artifacts/cl1271_response_shape/results.json"),
                  Path("artifacts/cl1398_gradual_drive/fit.json")])
    log = [json.loads(v) for v in (ROOT/"cost.jsonl").read_text().splitlines()]
    assert {r["file"] for r in log} == {f"{role}-{g}.json.gz" for role in trial.ROLES for g in range(4)}
    assert len(log) == 12
    for record in log:
        p = ROOT/record["file"]
        assert trial.digest(p) == record["sha256"]
        files.append(p)
    prior = json.loads(PRIOR.read_text())["broad"]
    data = json.loads((ROOT/"calibration.json").read_text())
    samples = list(trial.endings(s["game"] for p in trial.DONORS for s in trial.read(p)["rows"]))
    assert samples == data["samples"]
    assert data["commands"] == [trial.commands(samples, b) for b in (False, True)]
    items = []
    for g, setup in enumerate(data["setups"]):
        files.append(trial.SOURCE/f"part-{g}.json.gz")
        rows = trajectories(g)
        assert rows["frozen"]["seed"] == setup["seed"]
        weights = setup["weights"]
        np.testing.assert_array_equal(np.ravel(weights["frozen"]), prior["mean"])
        np.testing.assert_array_equal(np.array(weights["table"])[[1, 0, 2]], weights["exchange"])
        for key, u, q in zip(("table", "generic"), data["commands"], setup["measured"], strict=True):
            w = dense(np.array(u)[:, 1:4], q, prior)
            np.testing.assert_allclose(w, weights[key], rtol=0, atol=1.e-10)
        diff = {a+"/"+b: divergence(rows[a], rows[b]) for a, b in combinations(ROLES, 2)}
        metrics = movement(rows)
        observed = {}
        for k, row in rows.items():
            assert row["local_body"] == np.array(weights[k])[:, :3].sum(1).tolist()
            issued = np.array([t["issued"] for t in row["trace"]])/trial.STEP
            assert abs(issued).max() <= 34 and abs(np.diff(issued, axis=0)).max() <= 8
            assert all(x["choice"]["body"] == row["local_body"] for x in row["trace"] if x["choice"])
            assert row["contacts"][0] == rows["frozen"]["contacts"][0]
            observed[k] = dict(run=powered(row["contacts"]), end=row["end"],
                               contacts=row["contacts"], active=any(t["started"] for t in row["trace"]),
                               count_mae=estimate_error(rows["frozen"], weights[k]),
                               motion=metrics[k], thresholds=[powered(row["contacts"], m)
                                                             for m in range(35, 56, 5)])
        items.append(dict(seed=setup["seed"], divergence=diff, observed=observed))
    assert len(items) == 4
    pins = {str(p.resolve().relative_to(Path.cwd())): trial.digest(p) for p in set(files)}
    assert all(pins[k] == parent[k] for k in pins if k in parent)
    return dict(pins=dict(sorted(pins.items())), desk=desk.SOURCE,
                desk_sha256=sha256(desk.recorded().encode()).hexdigest(),
                items=items, summary=summary(items),
                generation_cpu=log[-1]["cpu"])


def verify():
    """Costlier independent check of actuator and issued decisions, no rendering."""
    from . import renew_motion as base, renew_motion_score as score
    data = json.loads((ROOT/"calibration.json").read_text())
    assert data == trial.calibrate(base, data["samples"])
    receipts = 0
    for g, setup in enumerate(data["setups"]):
        rows = trajectories(g)
        with base.condition("cl1420", "vision") as run, run.setup(g):
            mechanics = run.play.job.run.alternate(g)
        for role, row in rows.items():
            trial.actuate(row, mechanics, [])
            profile = base.SimulationProfile()
            profile.model.w[:] = np.ravel(setup["weights"][role])
            with patch.object(score.original.arm, "Profile", lambda: profile):
                score.check([row], g, None)
            receipts += len(row["trace"])
    return receipts


if __name__ == "__main__":
    report = analyze()
    path = ROOT/"results.json"
    if sys.argv[1:] == ["--record"]:
        with path.open("x") as f:
            print(json.dumps(report, allow_nan=False), file=f)
    else:
        assert report == json.loads(path.read_text())
    if sys.argv[1:] == ["--verify"]:
        print("Verified receipts", verify())
    print(json.dumps(report["summary"], indent=2))
    print("CPU", trial.cpu())
