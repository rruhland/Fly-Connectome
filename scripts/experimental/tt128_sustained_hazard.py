"""Can achieved outgoing flight explain sustained rally survival across different release recordings?"""

from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from .tt4_transfer_trial import _hash, _read, _write

ROOT = Path("artifacts/tt128_sustained_hazard")
TRAIN = [
    Path("artifacts/tt80_continuous_games/live.json.gz"),
    Path("artifacts/tt107_continued_interception/live.json.gz"),
]
EVAL = Path("artifacts/tt111_fresh_continuation/live-96.json.gz")
HORIZONS = (1, 3, 5)


def extract(rows):
    features = []
    labels = []
    age = []
    ids = []
    previous = []
    for i, row in enumerate(rows):
        paid = [o for o in row["placements"]["delivered"] if o.get("near_landed")]
        if len(paid) != row["score"]["learner"]:
            raise ValueError("Paid opportunity count differs")
        last = None
        for j, offer in enumerate(paid):
            tick = offer["near_contact"]["step"]
            e = next(
                e
                for e in row["events"]
                if e["step"] >= tick
                and e["kind"] == "separation"
                and e.get("collider") == "learner_racket"
            )
            v = np.array([*e["ball"], *e["velocity"], *e["spin"]])
            features.append(v)
            labels.append([len(paid) - 1 - j >= h for h in HORIZONS])
            previous.append(v if last is None else last)
            last = v
            age.append(np.log1p(min(j, 20)))
            ids.append(i)
    return tuple(np.array(x) for x in (features, previous, age, labels, ids))


def make_basis(fit, seed):
    mu = np.median(fit, axis=0)
    scale = np.maximum(
        np.quantile(fit, 0.75, axis=0) - np.quantile(fit, 0.25, axis=0), 1e-4
    )
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(fit.shape[1], 96)) / np.sqrt(fit.shape[1])
    offset = rng.uniform(-np.pi, np.pi, 96)

    def apply(raw):
        x = np.clip((raw - mu) / scale, -5, 5)
        return np.column_stack((x, np.cos(x @ w + offset)))

    return apply


def forecast(arrays, labels):
    F = [np.ones((len(arrays[0][0]), 1))]
    T = [np.ones((len(arrays[0][1]), 1))]
    for j, (train, test) in enumerate(arrays):
        f = make_basis(train, 128001 + j)
        F.append(f(train))
        T.append(f(test))
    fit, held = np.column_stack(F), np.column_stack(T)
    penalty = np.eye(fit.shape[1]) * 12
    penalty[0, 0] = 0
    return np.clip(
        held @ np.linalg.solve(fit.T @ fit + penalty, fit.T @ labels), 0.005, 0.995
    )


def performance(y, v):
    order = np.argsort(v, kind="stable")
    tail = max(1, len(y) // 5)
    a = int(y.sum())
    b = len(y) - a
    return dict(
        n=len(y),
        base=float(y.mean()),
        brier=float(np.mean((y - v) ** 2)),
        auc=float((rankdata(v)[y].sum() - a * (a + 1) / 2) / (a * b)),
        lowest_quintile=float(y[order[:tail]].mean()),
        highest_quintile=float(y[order[-tail:]].mean()),
    )


def run():
    docs = [_read(p) for p in TRAIN + [EVAL]]
    past = [r for d in docs[:2] for r in d["rows"]]
    known = {c["id"] for d in docs[:2] for c in d["cards"][: len(d["rows"])]}
    evaluation = docs[-1]
    cases = [
        (c, r)
        for c, r in zip(evaluation["cards"], evaluation["rows"])
        if c["id"] not in known
    ]
    X, P, A, Y, _ = extract(past)
    U, Q, B, V, game = extract([r for c, r in cases])
    configs = {}
    for name, arrays in dict(
        age=[(A[:, None], B[:, None])],
        flight=[(X[:, :6], U[:, :6])],
        flight_with_spin=[(X, U)],
        current_and_history=[(X, U), (P, Q), (A[:, None], B[:, None])],
    ).items():
        pred = forecast(arrays, Y)
        configs[name] = {
            h: performance(V[:, k], pred[:, k]) for k, h in enumerate(HORIZONS)
        }
        configs[name]["by_game_brier_sums"] = [
            [
                c["id"],
                int(sum(game == i)),
                np.sum((pred[game == i] - V[game == i]) ** 2, axis=0).tolist(),
            ]
            for i, (c, _) in enumerate(cases)
        ]
    ROOT.mkdir(exist_ok=True)
    _write(
        ROOT / "report.json",
        dict(
            train_files={str(p): _hash(p) for p in TRAIN},
            evaluation=_hash(EVAL),
            training_points=len(past),
            held_points=len(cases),
            training_strokes=len(X),
            held_strokes=len(U),
            horizons=HORIZONS,
            models=configs,
            constant_brier=np.mean((Y.mean(axis=0) - V) ** 2, axis=0).tolist(),
            note="Exploratory physical afterstate analysis, including true post-release spin. No model acts or receives these evaluator measurements. The age index is known at the current achieved legal stroke. Future scores supply labels only. Within-point rows are dependent.",
        ),
    )


if __name__ == "__main__":
    run()
