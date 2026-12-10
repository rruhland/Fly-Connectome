"""Learn a reference for outgoing motion from real public rewards and assess it on new games."""
from pathlib import Path
from statistics import median

import numpy as np

from .tt4_transfer_trial import _read, _write, _hash


def observations(files):
    rows = []
    for f in files:
        game = _read(f)
        if not game["complete"]:
            raise ValueError("Missing complete chronological game")
        for point in game["points"]:
            for label in point["score_feedback"]:
                rows.append(dict(id=point["card"]["id"], legal=bool(label["legal"]),
                                 optical=label["measured_departure"]))
    return rows


def separation(paid, missed):
    if not paid or not missed:
        return None
    return float(np.mean([float(a < b) + .5 * (a == b) for a in paid for b in missed]))


def main():
    first = Path("artifacts/tt571_actuated_course")
    fresh = Path("artifacts/tt575_fresh_fault_credit")
    fit = sorted(first.glob("public-online-carried-*.json.gz"))
    held = sorted(fresh.glob("all-*.json.gz"))
    if len(fit)!=24 or len(held)!=24:
        raise ValueError("Use the two entire assigned courses")
    examples = observations(fit)
    test = observations(held)
    if {r["id"] for r in examples} & {r["id"] for r in test}:
        raise ValueError("Overlapping real point launches")
    # A new learner may use its own successful camera observations as reusable
    # references. All three velocity coordinates are in the sensor's own units.
    seen = np.array([r["optical"] for r in examples if r["legal"] and r["optical"] is not None])
    center = np.mean(seen,axis=0)
    covariance = np.cov(seen.T)
    # Fixed shrinkage toward the marginal variances for numerically stable distance.
    covariance = .9 * covariance + .1 * np.diag(np.diag(covariance))
    rows = []
    for r in test:
        optical = r["optical"]
        distance = None
        if optical is not None:
            difference = np.asarray(optical)-center
            distance = float(difference @ np.linalg.solve(covariance,difference))
        rows.append(dict(**r,distance=distance))
    by_pay = {k:[r["distance"] for r in rows if r["legal"]==status and r["distance"] is not None]
              for k,status in (("paid",True),("missed",False))}
    stats = dict(training_paid_visible=len(seen), test_paid=sum(r["legal"] for r in rows),
        test_missed=sum(not r["legal"] for r in rows), visible={k:len(v) for k,v in by_pay.items()},
        median_distance={k:median(v) for k,v in by_pay.items()}, visible_pair_auc=separation(**by_pay))
    root=Path("artifacts/tt576_observed_effect")
    root.mkdir(exist_ok=True)
    _write(root/"held-camera.json",dict(method="Fixed successful-flight reference in public stereo velocity coordinates; "
        "fitted on all earlier visible awards. The test uses a separate course, with all visible paid/fault samples "
        "retained. Missing camera flight measurements are separately counted, never classified as misses. "
        "The score describes an already issued flight; it is not an action available before the stroke.",
        train_sha256={f.name:_hash(f) for f in fit}, test_sha256={f.name:_hash(f) for f in held},
        center=center.tolist(), covariance=covariance.tolist(), stats=stats, rows=rows))
    print(stats)


if __name__ == "__main__":
    main()
