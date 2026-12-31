"""Paired fits to isolate the coverage of training angles. Secondary development only."""
from pathlib import Path
from time import process_time
import json

import numpy as np

from . import pitch_share127_factors as change, pitch_share127_train as train
from .pitch_share127_train import fit, ROOT, W, scores, run, bank
from .pitch_share127_screen import describe

ROLES = ("widened", "narrow", "prior", "reset", "frozen")
WEIGHTS = ROOT/"range.npz"
SEED = 2128200


def pins():
    return train.files() | fit.src.pin([Path(__file__), Path(change.__file__), ROOT/"RANGE.md", ROOT/"factors.json"])


def draw(seed, wide, n=8, offers=4, test=False):
    d = train.batch(seed, n, offers, test)
    d.lens[..., 5] += .030
    if wide:
        tilt = d.p[..., 108]
        d.p[:] = change.slope(d.p, np.deg2rad(-2.)+1.8*(tilt-np.deg2rad(-4.)))
    return d


def train_one(wide):
    start = process_time()
    es = bank.es.Population(np.zeros(W), np.random.default_rng([SEED, 127]), .65, 18)
    history = []
    for i in range(96):
        d = draw(SEED+i, wide)
        y = run(d, np.vstack([es.proposals(), es.mean, np.zeros(W)]))
        n = y[..., 1]
        charge = (n == 0) & (n[-1] > 0)
        score = (train.objective(y)-1.85*charge).mean(axis=(1, 2))
        history.append([*score[-2:], max(score[:-2]), es.scale, *scores(y[-2]), *scores(y[-1])])
        es.update(score[:-2])
        if (i+1) % 24 == 0:
            print(wide, i+1, scores(y[-2]), round(process_time()-start, 2), flush=True)
    return es.mean, history


def load():
    with np.load(WEIGHTS, allow_pickle=False) as a:
        assert pins() == json.loads(str(a["pins"]))
        w, n = a["weights"]
        return dict(zip(ROLES, (w, n, w*0, w, w), strict=True))


def main():
    start = process_time()
    pairs = [train_one(wide) for wide in (True, False)]
    w = np.stack([p[0] for p in pairs])
    data, tapes = {}, {}
    for k in ROLES[:2]:
        rows = []
        for i in range(12):
            d = draw(2128400+i, k == "widened", 16, 8, True)
            a = run(d, [*w, np.zeros(W)])
            extra = [run(d, w[0], r)[0] for r in ROLES[-2:]]
            np.testing.assert_array_equal(a[0, :, 0], extra[0][:, 0])
            rows.append([*a, *extra])
        tapes[k] = np.concatenate(rows, axis=1)
        data[k] = describe(tapes[k], ROLES)
        print(k, [r["all"]["reached"] for r in data[k].values()], flush=True)
    with WEIGHTS.open("xb") as f:
        np.savez_compressed(f, pins=json.dumps(pins()), weights=w, history=[p[1] for p in pairs], **tapes)
    fit.src.write(ROOT/"range.json", dict(results=data, files=fit.src.pin([WEIGHTS]), cpu=process_time()-start))


if __name__ == "__main__":
    main()
