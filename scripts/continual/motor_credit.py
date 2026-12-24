"""CL863. Can one joint's unexpected movement predict another's next error?"""
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
from time import process_time

import numpy as np

from . import motion_quality as motion, native_residual_priors as local

ROOT = Path("artifacts/cl863_motor_credit")
PANELS = {
    "cl858_desk_return": ("baseline", "native", "clock", "confidence"),
    "cl859_motion_residual": ("residual", "rotated", "confidence", "omit"),
}
BASE = "cl858_baseline"


@dataclass
class Fit:
    gram: np.ndarray
    rhs: np.ndarray

    @classmethod
    def empty(cls, width):
        return cls(np.tile(np.eye(width), (3, 1, 1)), np.zeros((3, width)))

    def read(self):
        return np.linalg.solve(self.gram, self.rhs[..., None])[..., 0]

    def predict(self, x, y, frozen=False):
        """Batch execution of prequential ridge. Each row sees only earlier labels."""
        if frozen:
            return (x * self.read()).sum(axis=-1), self
        g = self.gram + np.cumsum(x[..., None] * x[..., None, :], axis=0)
        b = self.rhs + np.cumsum(x * y[..., None], axis=0)
        before_g = np.concatenate((self.gram[None], g[:-1]))
        before_b = np.concatenate((self.rhs[None], b[:-1]))
        c = np.linalg.solve(before_g, before_b[..., None])[..., 0]
        return (x * c).sum(axis=-1), Fit(g[-1], b[-1])

    def transfer(self, other, confidence=False):
        # Both independently acquired fits include a unit prior. Keep only one.
        gram = self.gram + (other.gram - np.eye(self.gram.shape[-1]))
        rhs = (gram @ self.read()[..., None])[..., 0] if confidence else self.rhs + other.rhs
        return Fit(gram, rhs)


def evidence(forecast, observed):
    """Three features available after the command, before its encoder receipt."""
    err = observed - forecast
    lag, delta = local.previous(forecast), local.previous(err)
    num, den = lag * delta, lag**2
    own = num / (den + .125**2)
    others = (num.sum(axis=1, keepdims=True) - num) / (
        den.sum(axis=1, keepdims=True) - den + .125**2)
    return np.stack((delta, forecast * own, forecast * others), axis=-1), err


def predict_local(fit, sample):
    accel, fit = fit.predict(sample.design, sample.response)
    previous = sample.design[:, :, 6]
    base, observed = accel + previous, sample.response + previous
    x, y = evidence(base, observed)
    return fit, x, y, base, observed


def acquire(samples):
    body = Fit.empty(8)
    full, rotated, own = Fit.empty(3), Fit.empty(3), Fit.empty(2)
    n = 0
    for sample in samples:
        body, x, y, _, _ = predict_local(body, sample)
        n += len(y)
        _, full = full.predict(x, y)
        _, rotated = rotated.predict(x, np.roll(y, 1, axis=1))
        _, own = own.predict(x[..., :2], y)
    return body, full, rotated, own, n


def initial(table, desk):
    _, a, _, left, _ = table
    _, b, rotated, right, _ = desk
    joined = a.transfer(b)
    return dict(shared=joined, table=a, confidence=a.transfer(b, True),
                rotated=a.transfer(rotated), frozen=joined, cold=Fit.empty(3),
                own=left.transfer(right))


def desk_offer(row):
    reads = row["prefix"]["prep"] + row["trace"]
    q = np.asarray([r["encoder"] for r in reads])
    sent = np.asarray([r["issued"][1:4] for r in reads])
    ref = local.previous(sent)
    return local.signals((sent - ref)[:-1], np.diff(q, axis=0),
                         (ref - q)[:-1], local.DESK_STEP)


def turns(previous, now):
    return (previous * now < 0) & (abs(previous) * 60 > 3) & (abs(now) * 60 > 3)


def warnings(previous, design):
    """Exploratory directional flags. No fit and no use in the decision."""
    now, last, gap = [design[..., i] * local.TABLE_STEP for i in (0, 1, 5)]
    vectors = dict(gap=gap, issued_gap=gap + now, step=now, last=last, change=now - last)
    return {name: turns(previous, vector) for name, vector in vectors.items()}


def assess(point, offset, predict, observed, design):
    sl = slice(offset, offset + 30)
    before, after = design[sl, :, 6] * local.TABLE_STEP, observed[sl] * local.TABLE_STEP
    actual = turns(before, after)
    rows = point["obs"][offset:offset + 31]
    assert len(rows) == 31
    q, ref = np.rad2deg([r[2:] for r in rows]).transpose(1, 0, 2)
    np.testing.assert_allclose(after, np.diff(q[:, 1:4], axis=0), atol=1e-12)
    record = dict(card=point["card"]["id"], offset=offset, models={},
                  actual=actual.sum(axis=0).tolist())
    record["exploratory"] = {
        name: [int((actual & flag).sum()), int((~actual & flag).sum())]
        for name, flag in warnings(before, design[sl]).items()
    }
    for label, trace in (("position", q), ("reference", ref)):
        metrics = motion.score(np.arange(31) / 60, trace, motion.AXES)
        record[label] = [metrics[axis]["reversals"] for axis in motion.AXES]
    for name, pred in predict.items():
        value = pred[sl] * local.TABLE_STEP
        estimated = turns(before, value)
        error = abs(value - after)
        record["models"][name] = dict(
            first=float(error[0].mean()), early=float(error[:5].mean()),
            opening=float(error.mean()), by_joint=error.mean(axis=0).tolist(),
            miss=(actual & ~estimated).sum(axis=0).tolist(),
            false=(~actual & estimated).sum(axis=0).tolist())
    return record


def panel(games, body, fits):
    starts = []
    for game in games:
        request = game["requests"][0]
        assert game["complete"] and request["recovery"] - request["tick"] >= 30
        offset = request["tick"]
        for p in game["points"]:
            m = local.point(p)
            body, x, y, base, observed = predict_local(body, m)
            pred = dict(local=base, velocity=m.design[:, :, 6])
            for name, fit in fits.items():
                add, fits[name] = fit.predict(x[..., :fit.rhs.shape[-1]], y, name == "frozen")
                pred[name] = base + add
            if 0 <= offset < len(p["obs"]):
                starts.append(assess(p, offset, pred, observed, m.design))
            offset -= len(p["obs"])
    assert len(starts) == len(games) == 8
    return starts


def summarize(starts):
    summary = {k: np.sum([s[k] for s in starts], axis=0).tolist()
               for k in ("position", "reference", "actual")}
    models = {}
    for name in starts[0]["models"]:
        rows = [s["models"][name] for s in starts]
        data = {k: np.mean([r[k] for r in rows], axis=0).tolist()
                for k in ("first", "early", "opening", "by_joint")}
        data.update({k: np.sum([r[k] for r in rows], axis=0).tolist() for k in ("miss", "false")})
        data["errors"] = sum(data["miss"] + data["false"])
        models[name] = data
    diff = np.array([s["models"]["table"]["early"] - s["models"]["shared"]["early"]
                     for s in starts])
    summary["exploratory"] = {
        k: np.sum([s["exploratory"][k] for s in starts], axis=0).tolist()
        for k in starts[0]["exploratory"]
    }
    return dict(**summary, models=models, better=int((diff > 1e-12).sum()),
                worse=int((diff < -1e-12).sum()), trim_deg=float((diff.sum()-diff.max())/7))


def decision(summaries):
    primary = summaries[BASE]
    models = primary["models"]
    loss = models["shared"]["early"]
    checks = {k: loss <= .9 * models[k]["early"] for k in ("table", "frozen", "cold")}
    checks.update({k: loss < models[k]["early"]
                   for k in ("confidence", "rotated", "own", "local", "velocity")})
    checks["trim"] = primary["trim_deg"] > 0
    for panel_name, info in summaries.items():
        m = info["models"]
        for key in ("opening", "errors"):
            checks[f"{panel_name}_{key}"] = m["shared"][key] <= m["table"][key]
    return dict(checks=checks, advance=all(checks.values()))


def study():
    files = {Path(module.__file__) for module in (local, local.stream, motion)}
    files.update((Path(__file__), ROOT / "PROTOCOL.md"))

    def read(path):
        files.add(path)
        with gzip.open(path) as f:
            return json.load(f)

    games = read(local.stream.DONOR)["games"]
    ids = {p["card"]["id"] for g in games for p in g["points"]}
    offers = [r for stream in (0, 1)
              for r in read(ROOT.parent / f"cl854_response_recall/part-{stream}-1.json.gz")
              if r["role"] == "recall"]
    assert len(games) == 24 and [r["seed"] for r in offers] == list(range(85401, 85419))
    table = acquire(local.point(p) for g in games for p in g["points"])
    desk = acquire(desk_offer(row) for row in offers)
    starts = {}
    for archive, roles in PANELS.items():
        for i, role in enumerate(roles):
            d = read(ROOT.parent / archive / role / f"live-{i}.json.gz")
            assert role == d["role"]
            assert ids.isdisjoint(p["card"]["id"] for g in d["games"] for p in g["points"])
            key = archive[:5] + "_" + role
            starts[key] = panel(d["games"], table[0], initial(table, desk))
    assert len({tuple((s["card"], s["offset"]) for s in rows) for rows in starts.values()}) == 1
    summaries = {k: summarize(v) for k, v in starts.items()}
    pins = {str(p.resolve().relative_to(Path.cwd())): sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)}
    return dict(pins=pins, intervals=dict(table=table[-1], desk=desk[-1]),
                coefficients={k: fit.read().tolist() for k, fit in initial(table, desk).items()},
                starts=starts, summaries=summaries, **decision(summaries))


if __name__ == "__main__":
    start = process_time()
    result = study()
    (ROOT / "results.json").write_text(json.dumps(result, allow_nan=False) + "\n")
    print(result["advance"], "CPU", process_time() - start)
