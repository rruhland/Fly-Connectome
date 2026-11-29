"""Check flight forecast preferences against paired physical actions and six common opponent draws."""

import numpy as np

from . import tt128_sustained_hazard as model
from .tt4_transfer_trial import _hash, _read, _write

DATA = model.ROOT.parent / "tt55_paired_afterstate"


def run():
    docs = [_read(p) for p in model.TRAIN]
    games = [(c, r) for d in docs for c, r in zip(d["cards"], d["rows"])]
    X, _, _, Y, index = model.extract([r for _, r in games])
    training_ids = np.array([games[j][0]["id"] for j in index])
    out = {}
    for split in ("train", "held"):
        filename = DATA / (split + ".json.gz")
        d = _read(filename)
        results = []
        for row in d["rows"]:
            arms = row["branches"]
            if [a["goal"] for a in arms[0]] != [a["goal"] for a in arms[1]]:
                raise ValueError("Different powered goal streams")
            U = []
            for arm in arms:
                vectors = []
                for sub in arm:
                    # The branch can end before the far-side reception.
                    sep = next(
                        e
                        for e in sub["events"]
                        if e["kind"] == "separation"
                        and e.get("collider") == "learner_racket"
                    )
                    vectors.append(np.r_[sep["ball"], sep["velocity"]])
                if not all(np.array_equal(vectors[0], v) for v in vectors):
                    raise ValueError(
                        "Opponent draw changed an already achieved own departure"
                    )
                U.append(vectors[0])
            mask = training_ids != row["id"]
            pred = model.forecast([(X[mask, :6], np.asarray(U))], Y[mask])[:, 0]
            chosen = int(np.argmax(pred))
            rates = np.array(
                [sum(bool(sub["landed"]) for sub in arm) / len(arm) for arm in arms]
            )
            results.append(
                dict(
                    id=row["id"],
                    scores=rates.tolist(),
                    pred=pred.tolist(),
                    chosen=chosen,
                    margin=float(pred.max() - pred.min()),
                    gain=float(rates[chosen] - rates.mean()),
                )
            )
        v = np.array([r["gain"] for r in results])
        rng = np.random.default_rng(128923)
        ids = np.array([r["id"] for r in results])
        means = [v[ids == i].mean() for i in np.unique(ids)]
        boot = rng.choice(means, (10000, len(means))).mean(1)
        out[split] = dict(
            n=len(v),
            preferred_better=int(sum(v > 0)),
            preferred_worse=int(sum(v < 0)),
            ties=int(sum(v == 0)),
            mean_gain=float(v.mean()),
            release_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
            source_sha256=_hash(filename),
            rows=results,
        )
    _write(model.ROOT / "paired.json", out)


if __name__ == "__main__":
    run()
