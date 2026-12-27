"""CL1899. Predict a camera-measured rise from the active prefix only."""
import numpy as np

from .opening_replay import LEVER
from .shared_reversal import signed_weight

ROLES = ("base", "full", "prior", "nominal", "opposite", "gentle", "half")


def feature(index, horizon, ratio, incoming, body, q, previous, issued):
    """Publish only contemporaneous public scalars and three pitch readings."""
    pos, last, request = (np.asarray(x, float) for x in (q, previous, issued))
    if any(x.shape != (3,) for x in (pos, last, request)):
        raise ValueError("Expected pitch vectors")
    v = ratio*abs(incoming) + (1+ratio)*.17
    nominal = 1000*v*v/19.62
    speed = (pos-last) @ LEVER * .030
    gap = (request-pos) @ LEVER
    x = np.array([1., (nominal-45.)/20., (horizon-1.)/1.5, (index-7.)/2.,
                  (ratio-.62)/.08, (body-.60)/.20, speed/.20, gap/10.])
    if not np.isfinite(x).all() or index < 5:
        raise ValueError("Invalid public sample")
    return dict(index=index, nominal=nominal, x=np.clip(x, -3., 3.))


def first(prefix):
    """Return immediately on the first nonzero camera weight."""
    previous = None
    for j, t in enumerate(prefix):
        c = t["choice"]
        h, ratio = c["originalH"], c["ratio"]
        if signed_weight(j, t["effect"]["n"], ratio, h):
            return feature(j, h, ratio, t["effect"]["request"]["incoming"],
                           np.mean(t["rateReadout"]["body"]), t["encoder"], previous["encoder"],
                           previous["issued"][1:4])
        previous = t
    return None


def fit(lessons):
    """Ridge fit from completed optical evidence. No imputation of missing arcs."""
    matrix = np.eye(8)*5.
    rhs = np.zeros(8)
    labels = []
    for row, value in lessons:
        if row is None or value is None:
            continue
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Invalid completed optical height")
        target = min(120., value)
        x = np.asarray(row["x"], float)
        matrix += np.outer(x, x)
        rhs += x*(target-row["nominal"])
        labels.append(target)
    return dict(n=len(labels), mean=np.mean(labels) if labels else None, coef=np.linalg.solve(matrix, rhs))


def strength(height):
    return float(np.clip((height-50.)/18., 0., 1.))


def predict(model, row):
    if row is None:
        return None
    prior = float(row["nominal"] + np.dot(model["coef"], row["x"]))
    s = strength(prior)
    return dict(prior=prior, nominal=row["nominal"], mean=model["mean"],
                scale=dict(base=0., full=1., prior=s, nominal=strength(row["nominal"]),
                           opposite=1-s, gentle=.5*s, half=.5))
