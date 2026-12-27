"""CL1811. Empirical paired credit from other launches, no simulator dependency."""
import numpy as np

from . import contact_rethink_search as search, intercept_memory as memory

PLAN = search.model.ROOT / "DIRECT.md"
LOCK = "82730c6a00d10fca114fae2638b5434659a4a40be481393bf9377a351cf421a5"
OUT = search.model.ROOT / "direct.json.gz"
ROLES = ("early", "paired", "constant", "rolled")
SCALE = np.array([.043, .035, .052, .24, .29, .42])


def eligible(f, radius):
    return f[1] > 1.20 and radius > .055


def features(f):
    fold = np.array(f, dtype=float)
    fold[[0, 3]] *= np.sign(fold[0]) or 1.
    return fold/SCALE


def options():
    """Paired perturbations on ten components favoring similar blade direction."""
    p, s, e, w, r, *drive = np.random.default_rng(1811).normal(size=(10, 48))
    # Canonical left shot. Counter-rotate the distal joints as pan increases.
    pan = .105*p
    shoulder, elbow = .120*s, .060*e
    flex = -.9*pan-shoulder-elbow+.048*w
    roll = -.86*pan+.036*r
    q = np.column_stack((pan, shoulder, elbow, flex, roll))
    delta = np.column_stack((q/.110, .22*np.array(drive).T))
    return np.vstack((np.zeros(10), delta, -delta))


def clock(bank, f):
    ix, w = memory.address(bank[0], f)
    return max(12., 60*f[2]+float(w@bank[1][ix, 10]))


def commands(base, lead, f, time, limits, indices):
    sign = -(np.sign(f[0]) or 1.)
    x = options()[indices]*np.tile([sign, 1., 1., 1., sign], 2)
    return search.tapes(base, x, lead, time, limits)


def train(rows):
    keys = np.stack([features(r["f"]) for r in rows])
    reward = np.asarray([r["wins"] for r in rows], dtype=float).mean(1)
    return keys, reward-reward[:, :1]


def choose(practice, f, role):
    if role not in ROLES:
        raise ValueError(role)
    if role == "early":
        return 0
    keys, gains = practice
    d = ((keys-features(f))**2).sum(1)
    w = np.ones_like(d) if role == "constant" else np.exp(-.5*(d-d.min()))
    if role == "rolled":
        gains = np.roll(gains, len(keys)//2, axis=0)
    score = w@gains/w.sum()
    length = np.linalg.norm(options(), axis=1)
    return int(np.lexsort((np.arange(len(score)), length, -score.round(12)))[0])
