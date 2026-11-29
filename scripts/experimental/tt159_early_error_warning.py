"""Can observed outgoing flight identify an imminent real receiving loss before the opponent strikes?"""

import argparse
from pathlib import Path

import numpy as np
from scipy.special import expit
from scipy.stats import rankdata

from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json
from .tt50_far_readout import GATES, ROOT as CAMERA

ROOT = Path("artifacts/tt159_early_error_warning")
PLAN = ROOT / "protocol.json"
GROUPS = {
    "train": (CAMERA / "practice-episodes", Path("artifacts/tt42/learning-48.json.gz")),
    "exam": (
        CAMERA / "untrained-episodes",
        Path("artifacts/tt46_season/learning-24.json.gz"),
    ),
}


def seal():
    ROOT.mkdir(exist_ok=True)
    packet = dict(
        sources={
            k: dict(
                control=_hash(p),
                rgb={q.name: _hash(q) for q in sorted(folder.glob("game-*.json.gz"))},
            )
            for k, (folder, p) in GROUPS.items()
        },
        rule="On the archived ordinary control games, learn actual subsequent miss probabilities from the state observed on the arm's own outbound shot and the optical forecast of the partner. Separate fits for the four fixed outbound camera gates. A late comparator sees the actually observed next incoming stereo flight at y=-1.10; it cannot supply an early forecast. Fit only on the 48 practice games; freeze throughout the 24 release-disjoint exam games. Count games/release IDs, all delivered opportunities, missing optical records, forecasts and real outcomes. Use one fixed regularized logistic model with square and pairwise terms and observations normalized only by the training sample. For possible early intervention require a prereferee prediction >=0.5 associated with at least five physical misses on at least three held releases, >=75% precision, lower Brier loss than constant training prevalence and median observed lead >=0.25s before far paddle strike. The two earliest eligible gates (if any) may be used on new actual games. Below-threshold results are reported as a mechanism limit and no interventions are promoted.",
    )
    if PLAN.exists() and _read(PLAN) != packet:
        raise ValueError("Changed warning study")
    _write(PLAN, packet)


def dataset(name, design):
    folder, p = GROUPS[name]
    if _hash(p) != design["control"]:
        raise ValueError("Changed regulator")
    d = _read(p)
    by = {str(g): [] for g in GATES}
    by["incoming"] = []
    total = missed = 0
    for i, r in enumerate(d["rows"]):
        c = d["cards"][i]
        f = folder / f"game-{i:03d}.json.gz"
        if _hash(f) != design["rgb"][f.name]:
            raise ValueError("Changed public observations")
        frames = _read(f)
        if frames["id"] != c["id"] or frames["point_events"] != digest_json(
            r["events"]
        ):
            raise ValueError("Optical frames and paid native game do not agree")
        offers = [o for o in r["placements"]["delivered"] if o.get("far_contact")]
        real = [(j, o) for j, o in enumerate(offers) if o.get("near_bounce")]
        total += len(real)
        missed += sum(not o["near_landed"] for _, o in real)
        far = np.array([o["far_contact"]["time"] for o in offers])
        issued = set()
        for leg in frames["observed"]:
            j = np.searchsorted(far, leg["tick"] / 60.0, side="left") - 1
            if j < 0 or not offers[j].get("near_bounce"):
                continue
            o = offers[j]
            y = int(not o["near_landed"])
            for s in leg["decisions"]:
                g = str(s["gate"])
                lead = far[j] - s["tick"] / 60.0
                if not 0 < lead < 110 / 60 or (g, j) in issued:
                    continue
                issued.add((g, j))
                by[g].append((c["id"], y, np.r_[s["x"][:6], s["forecast"]], lead))
            if ("incoming", j) not in issued:
                issued.add(("incoming", j))
                by["incoming"].append((c["id"], y, np.array(leg["target"]), 0.0))
    return by, dict(
        total=total,
        misses=missed,
        games=len(d["rows"]),
        distinct_releases=len({c["id"] for c in d["cards"][: len(d["rows"])]}),
    )


def basis(x, mean, scale):
    z = np.clip((x - mean) / scale, -4.0, 4.0)
    i, j = np.triu_indices(z.shape[1])
    return np.c_[np.ones(len(z)), z, z[:, i] * z[:, j]]


def evaluate(train, exam):
    tx = np.array([r[2] for r in train])
    ty = np.array([r[1] for r in train])
    mean, scale = tx.mean(0), np.maximum(tx.std(0), 0.001)
    x = basis(tx, mean, scale)
    weights = np.zeros(x.shape[1])
    penalty = 8.0 * np.eye(x.shape[1])
    penalty[0, 0] = 0.02
    for _ in range(24):
        p = expit(x @ weights)
        grad = x.T @ (ty - p) - penalty @ weights
        step = np.linalg.solve(x.T @ ((p * (1 - p))[:, None] * x) + penalty, grad)
        weights += step
        if np.max(abs(step)) < 1e-7:
            break
    hx = np.array([r[2] for r in exam])
    y = np.array([r[1] for r in exam])
    h = expit(basis(hx, mean, scale) @ weights)
    ids = np.array([r[0] for r in exam])
    threshold = h >= 0.5
    ranks = rankdata(h)
    pos = y.astype(bool)
    n = int(pos.sum())
    m = len(h) - n
    leads = np.array([r[3] for r in exam])
    moments = dict(
        brier=float(np.mean((h - y) ** 2)),
        base=float(np.mean((ty.mean() - y) ** 2)),
        auc=float((ranks[pos].sum() - n * (n + 1) / 2) / (n * m)),
        alerts=int(threshold.sum()),
        flagged_misses=int(y[threshold].sum()),
        flagged_miss_releases=int(len(set(ids[threshold & pos]))),
        precision=float(y[threshold].mean()) if threshold.any() else 0.0,
        median_far_lead=float(np.median(leads[threshold])) if threshold.any() else 0.0,
        opportunities=len(h),
        misses=n,
    )
    moments["eligible"] = bool(
        moments["flagged_misses"] >= 5
        and moments["flagged_miss_releases"] >= 3
        and moments["precision"] >= 0.75
        and moments["brier"] < moments["base"]
        and moments["median_far_lead"] >= 0.25
    )
    return moments, (mean, scale, weights)


def run():
    d = _read(PLAN)
    train, tr = dataset("train", d["sources"]["train"])
    exam, te = dataset("exam", d["sources"]["exam"])
    for k in train:
        if {r[0] for r in train[k]} & {r[0] for r in exam[k]}:
            raise ValueError("Rejected overlapping practice/validation releases")
    models = {}
    scores = {}
    for k in train:
        m, (mean, scale, w) = evaluate(train[k], exam[k])
        models[k + "-mean"] = mean
        models[k + "-scale"] = scale
        models[k + "-coefficients"] = w
        scores[k] = m
    np.savez_compressed(ROOT / "readouts.npz", **models)
    _write(
        ROOT / "results.json",
        dict(training=tr, exam=te, groups=scores, plan=_hash(PLAN)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("seal", "run"))
    (seal if p.parse_args().stage == "seal" else run)()
