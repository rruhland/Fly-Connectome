"""CL1661 supplement. Sample a bounded response family and grade the upper tail."""
import gzip
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from time import process_time

import numpy as np
from scipy.stats import qmc

from . import hold_forecast, relaxing_shoulder as model
from .relaxing_shoulder_score import ROOT, STEP, assess, digest, labels, quantize, summarize

LOCK = "c70d95d15af2858880560135e3c4f424b3be2ace640be3055748256e22e88041"


def radius(p):
    """Spectral radius of the frictionless homogeneous recurrence on (q, v, anchor)."""
    _, r, drive, _, k, a, f = p.T
    if np.any(f):
        raise ValueError("Need frictionless responses")
    matrix = np.stack((np.column_stack([1-drive-k, r, k]),
                       np.column_stack([-drive-k, r, k]),
                       np.column_stack([a, np.zeros(len(p)), 1-a])), axis=1)
    return abs(np.linalg.eigvals(matrix)).max(axis=1)


def pack(trials):
    lengths = [len(u) for _, u, _ in trials]
    valid = np.arange(max(lengths))[:, None] < lengths
    x, y = np.zeros(valid.shape), np.zeros(valid.shape)
    for i, (_, u, q) in enumerate(trials):
        x[:len(q), i] = u[:, 0]
        y[:len(q), i] = q
    return x, y, valid


def train(part, bank):
    u, q, valid = pack(part)
    magnitude = np.median(abs(u).max(axis=0))
    step = np.full((16, 1), -magnitude)
    loss, rebound = [], []
    for start in range(0, len(bank), 1024):
        p = bank[start:start+1024]
        loss.append(model.objective(model.simulate(u, p), q, valid))
        curves = model.simulate(step, p)[:, :, 0]
        rebound.append(np.diff(curves, axis=0).max(axis=0))
    return np.concatenate(loss), np.concatenate(rebound), magnitude


def events(test, bank):
    u, q, valid = pack(test)
    actual = np.stack([labels(np.diff(v)) for v in q.T], axis=1)
    actual[~valid[1:]] = 0
    index = np.nonzero(actual)
    matches, extras = [], []
    for start in range(0, len(bank), 1024):
        p = bank[start:start+1024]
        v = np.diff(quantize(model.simulate(u, p)), axis=0)
        turns = (v[1:] * v[:-1] < 0) & (abs(v[1:]) >= 2) & (abs(v[:-1]) >= 2)
        pred = np.zeros_like(v)
        pred[1:] = turns * np.sign(v[1:])
        pred[~valid[1:, None, :].repeat(len(p), axis=1)] = 0
        correct = pred.transpose(0, 2, 1)[index] == actual[index][:, None]
        matches.append(correct.T)
        extras.append(np.count_nonzero(pred, axis=(0, 2))-correct.sum(axis=0))
    return [f"{test[j][0]}/{i}" for i, j in zip(*index, strict=True)], np.vstack(matches), np.hstack(extras)


def main():
    start = process_time()
    dst = ROOT/"stress.json.gz"
    if dst.exists():
        raise FileExistsError(dst)
    assert digest(ROOT/"STRESS.md") == LOCK
    saved = ROOT/"results.json.gz"
    earlier = json.loads(gzip.decompress(saved.read_bytes()))
    raw = hold_forecast.recorded()
    assert sha256(raw.encode()).hexdigest() == earlier["pins"][hold_forecast.SOURCE]
    for key, token in earlier["pins"].items():
        if key != hold_forecast.SOURCE:
            assert digest(Path(key)) == token
    samples = [(key, quantize(np.array([x[1] for x in tape])/STEP),
                quantize(np.array([x[2][0] for x in tape])/STEP))
               for key, tape in hold_forecast.read(StringIO(raw))]
    draws = qmc.Sobol(6, scramble=True, seed=1661).random_base2(17)
    bank = np.column_stack([model.LOW[:-1] + (model.HIGH-model.LOW)[:-1]*draws, np.zeros(len(draws))])
    bank = np.vstack([bank, earlier["fits"]["no_friction"][0]])
    radii = radius(bank)
    bank = bank[radii < 1.]
    loss, rebound, magnitude = train(samples[:10], bank)
    limits = dict(close=loss <= 1.25*loss.min(), double=loss <= 2*loss.min(),
                  any=np.ones(len(bank), bool))
    selected = dict(minimum=loss.argmin())
    for name, subset in limits.items():
        indices = np.flatnonzero(subset)
        order = np.lexsort((loss[subset], -rebound[subset]))
        selected[name] = indices[order[0]]
    heldout = samples[10:]
    forecasts = {}
    for name, j in selected.items():
        p = bank[j:j+1]
        rows = [assess(key, u, q, model.simulate(u[:, :1], p)[:, 0, 0]) for key, u, q in heldout]
        forecasts[name] = dict(index=j, parameters=p[0], loss=loss[j], stress=rebound[j],
                               rows=rows, stats=summarize(rows))
    keys, hits, false = events(heldout, bank)
    a, b = hits[:, keys.index("51/8")], hits[:, keys.index("52/8")]
    conditions = dict(zip(keys, hits.T, strict=True), either=a | b, both=a & b)
    audit = {}
    for name, flag in conditions.items():
        matches = np.flatnonzero(flag)
        row = dict(counts={k: (flag & mask).sum() for k, mask in limits.items()})
        if len(matches):
            j = matches[loss[flag].argmin()]
            row.update(min_loss=loss[j], extra_at_min=false[j], min_extra=false[flag].min(),
                       params_at_min=bank[j])
        audit[name] = row
    for name, j in selected.items():
        assert hits[j].sum() == forecasts[name]["stats"]["hits"]
        assert false[j] == forecasts[name]["stats"]["extras"]
    pins = {str(p.resolve().relative_to(Path.cwd())): digest(p)
            for p in (ROOT/"STRESS.md", saved, Path(__file__))}
    payload = dict(pins=pins, stable=len(bank), rejected=int((radii >= 1).sum()),
                   sizes={k: v.sum() for k, v in limits.items()}, step=magnitude,
                   selected=forecasts, audit=audit, cpu=process_time()-start)
    with dst.open("xb") as f:
        f.write(gzip.compress(json.dumps(payload, default=lambda x: x.tolist(),
                                         allow_nan=False).encode(), mtime=0))
    print(payload["sizes"], payload["cpu"])
    for k, v in forecasts.items():
        print(k, v["loss"], v["stress"], v["stats"])
    print(json.dumps(audit, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
