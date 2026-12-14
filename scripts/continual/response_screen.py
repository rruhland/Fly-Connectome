"""CL001. Run from the project root with python -m scripts.continual.response_screen."""
from copy import deepcopy
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from .joint_response import Response

ROOT = Path("artifacts")
OUTPUT = ROOT / "cl001_joint_response"
PRACTICE = ROOT / "tt2321_body_samples"


def read(path):
    with (gzip.open(path) if path.suffix == ".gz" else path.open("rb")) as f:
        return json.load(f)


def targets(q, ref, actions, limits):
    """Check the public commands explain the next setpoints before using the tape."""
    rate, low, high = np.asarray(limits)[:, :5]
    commanded = np.clip(ref[:-1] + np.asarray(actions)[:len(ref)-1, :5] * rate, low, high)
    if q.shape != ref.shape or not np.isfinite(q).all():
        raise ValueError("Incomplete encoder stream")
    np.testing.assert_allclose(commanded, ref[1:], rtol=0, atol=1e-9)
    return commanded


def source(encoder=np.asarray):
    models = {name: Response() for name in ("carry", "wins", "faults")}
    ids, labels = set(), []
    # Public setpoint limits common to the SO-101. Validate against all commands.
    limits = read(ROOT / "tt2250_wrist_table/game-0.json.gz")["limits"]
    for slot in range(12):
        trial = read(ROOT / f"tt2260_low_after_high/online/fixed-{slot:02d}.json.gz")
        for point in trial["points"]:
            ids.add(point["card"]["id"])
            for window, credit in zip(point["windows"], point["credit"], strict=True):
                t = window["t"]
                assert credit["onset"] == t
                q, ref = (np.array([v[key][:5] for v in window["ticks"]]) for key in ("q", "ref"))
                cmd = targets(q, ref, point["actions"][t:], limits)
                q = encoder(q)
                role = "wins" if credit["legal"] else "faults"
                labels.append(role)
                for i in range(1, len(cmd)):
                    for learner in (models["carry"], models[role]):
                        learner.observe(q[i-1], q[i], cmd[i], q[i+1])
    return models, ids, {name: labels.count(name) for name in ("wins", "faults")}


def controls(prior):
    return dict(deepcopy(prior), frozen=deepcopy(prior["carry"]), cold=Response(), simple=Response())


def learn(models, q, cmd, i):
    for name in ("carry", "cold", "wins", "faults"):
        models[name].observe(q[i-1], q[i], cmd[i], q[i+1])


def errors(predictions, truth):
    return {k: float(1000 * np.mean(np.abs(v - truth))) for k, v in predictions.items()}


def cases():
    meta = read(ROOT / "tt2320_public_departures/observations.json")
    cuts = [ROOT / "tt2303_rapid_cuts/summary.json"] + [
        ROOT / f"tt2103_drill_cuts/{i}/summary.json" for i in range(4)]
    lookup = {r["prefix"]: r for path in cuts for r in read(path)["rows"]}
    result = {}
    for slot in range(3):
        path = PRACTICE / f"part-{slot}.npz"
        assert sha256(path.read_bytes()).hexdigest() == read(path.with_suffix(".json"))["data"]
        with np.load(path) as rows:
            k, q, ref = (rows[key] for key in ("k", "q", "ref"))
            for i in np.unique(k[k >= 14]):
                chosen = np.flatnonzero(k == i)
                assert len(chosen) == 24 and i not in result
                row = lookup[meta[i]["prefix"]]
                np.testing.assert_allclose(rows["x"][chosen[0]], row["onset"], atol=1e-8)
                result[i] = row["launch"], q[chosen[:6], :14], ref[chosen[:6], :13]
    return result


def table(prior, archive, indices, excluded):
    models = controls(prior)
    seen, rows = set(), []
    for k in indices:
        launch, q, ref = archive[k]
        assert launch not in excluded
        if launch in seen:
            continue
        seen.add(launch)
        assert np.isfinite(q).all() and np.isfinite(ref).all()
        np.testing.assert_allclose(q[:, 0] - q[0, 0], 0., atol=1e-10)
        assert np.all(np.any(ref[1:, :3] != ref[0, :3], axis=(1, 2)))
        pred = {name: model.contrasts(ref[:, :3]) for name, model in models.items()}
        pred.update(zero=0., shuffled=np.roll(pred["carry"], 1, axis=0))
        rows.append(dict(launch=launch, k=k, mae=errors(pred, q[1:, 3] - q[0, 3])))
        for i in range(1, 13):
            learn(models, q[0], ref[0], i)
    excluded.update(seen)
    return rows


def average(rows):
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def decision(rows):
    comparisons = {}
    for name in ("frozen", "cold"):
        base = np.array([row[name] for row in rows])
        gains = base - [row["carry"] for row in rows]
        comparisons[name] = dict(fraction=float(gains.sum() / base.sum()),
                                 without_best=float((gains.sum() - gains.max()) / (len(rows) - 1)))
    passed = all(r["fraction"] >= .10 and r["without_best"] > 0 for r in comparisons.values())
    return dict(comparisons=comparisons, passed=passed)


def wrist(prior, path):
    models = controls(prior)
    d = read(path)
    q, ref = (np.array([v[key][:5] for v in d["history"]]) for key in (1, 2))
    cmd = targets(q, ref, d["trial"]["actions"], d["limits"])
    rows, leverage = [], []
    for i in range(1, len(cmd)):
        if np.max(np.abs(cmd[i] - ref[i])) <= .001:
            continue
        preds = {}
        for name, learner in models.items():
            preds[name], uncertainty = learner.predict(q[i-1], q[i], cmd[i])
            if name == "carry":
                leverage.append(float(uncertainty.mean()))
        preds.update(zero=0., inertia=q[i] - q[i-1])
        rows.append(errors(preds, q[i+1] - q[i]))
        learn(models, q, cmd, i)
        if len(rows) == 60:
            break
    return dict(release=path.name[:2], count=len(rows), first=rows[0], early=average(rows[:5]),
                available=average(rows), early_leverage=float(np.mean(leverage[:5])))


def run():
    prior, ids, feedback = source()
    archive = cases()
    report = dict(source=dict(strokes=feedback, ids=sorted(ids),
                              models={k: dict(n=m.count, weights=m.weights.tolist()) for k, m in prior.items()}))
    for name, indices in (("rapid", range(14, 34)), ("deep", range(34, 77))):
        rows = table(prior, archive, indices, ids)
        maes = [row["mae"] for row in rows]
        full = average(maes)
        gate = decision(maes[:5])
        gate["passed"] &= full["carry"] < min(full[key] for key in ("simple", "shuffled", "zero"))
        report[name] = dict(first=maes[0], early=average(maes[:5]), full=full, gate=gate, rows=rows)
    paths = [ROOT / f"tt2344_fresh_slide/A{k}-assumed.json.gz" for k in "IJKL"]
    paths += [ROOT / f"tt2380_wrist_timing/A{k}-table.json.gz" for k in "MNOP"]
    drops = [wrist(prior, path) for path in paths]
    report["wrist"] = {key: average([r[key] for r in drops]) for key in ("first", "early", "available")}
    report["wrist"].update(rows=drops, gate=decision([r["early"] for r in drops]))
    return report


if __name__ == "__main__":
    result = run()
    (OUTPUT / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for name in ("rapid", "deep", "wrist"):
        print(name, {k: v for k, v in result[name].items() if k != "rows"})
