"""CL2030 synthetic opening states for offline evaluation. No court or player imports."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

ROOT = Path("artifacts/cl2030_rally_mixture")
CALIBRATION = ROOT / "calibration.json"
FIELDS = tuple(p + a for p in ("pos_", "vel_", "w_vel_") for a in "xyz")
SCHEMA = "cl2030-synthetic-opening-v1"
GROUP = 12
PARTITIONS = 8
ATTEMPTS = 32


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(data):
    return sha256(canonical(data)).hexdigest()


def fingerprint(row):
    return digest({k: row[k] for k in FIELDS})


def array(shots):
    return np.array([[row[k] for k in FIELDS] for row in shots], dtype=float)


def neighborhoods(x):
    """Every point occurs once per partition, including the sparse tails."""
    z = (x - x.mean(0)) / x.std(0)
    d2 = np.sum((z[:, None] - z[None, :]) ** 2, axis=2)
    radius = np.sum(z**2, axis=1)
    rng = np.random.default_rng(203000)
    groups = []
    for _ in range(PARTITIONS):
        alive = np.ones(len(x), dtype=bool)
        while alive.any():
            pool = np.flatnonzero(alive)
            # Early preference for peripheral seeds avoids stranding them at the end.
            candidates = rng.choice(pool, min(len(pool), 32), replace=False)
            pivot = candidates[np.argmax(radius[candidates])]
            group = pool[np.argsort(d2[pivot, pool], kind="stable")[:GROUP]]
            groups.append(group)
            alive[group] = False
    return np.stack(groups)


def contrasts(rng):
    """Random plane orthogonal to the constant vector, with load on every member."""
    phases = (rng.permutation(GROUP) + rng.uniform(-.4, .4, GROUP)) * (2 * np.pi / GROUP)
    a, b = np.cos(phases), np.sin(phases)
    a -= a.mean()
    a /= np.linalg.norm(a)
    b -= b.mean()
    b -= a * np.dot(a, b)
    b /= np.linalg.norm(b)
    return np.stack((a, b))


def rotation(axes, angle):
    c, s = np.cos(angle), np.sin(angle)
    change = np.array(((c - 1, -s), (s, c - 1)))
    return np.eye(GROUP) + axes.T @ change @ axes


def address(seed, game, point):
    values = (seed, game, point)
    if any(type(v) is not int or not 0 <= v < 2**32 for v in values):
        raise ValueError("Use three unsigned 32-bit Python integers")
    if 91000000 <= seed <= 91099999:
        raise ValueError("Reserved evaluation seed")
    return values


class Openings:
    """One draw per address. Receipts and simulated initial states stay evaluator-side."""

    def __init__(self, calibration):
        self.calibration = digest(calibration)
        rows = calibration["shots"]
        self.ids = np.array([r["id"] for r in rows], dtype=np.int64)
        self.x = array(rows)
        self.limits = np.array(calibration["bounds"])
        self.spin_max = 1.05 * np.linalg.norm(self.x[:, 6:], axis=1).max()
        if (calibration["schema"] != SCHEMA or tuple(calibration["fields"]) != FIELDS
                or self.x.shape != (504, 9) or len(set(self.ids)) != len(rows)
                or len(np.unique(self.x, axis=0)) != len(rows)
                or self.limits.shape != (2, 6) or not self.admissible(self.x)
                or not np.all(self.x.std(0) > 0)):
            raise ValueError("Invalid CL2030 measurements or bounds")
        self.groups = neighborhoods(self.x)

    def admissible(self, rows):
        low, high = self.limits
        return (np.isfinite(rows).all() and (low < rows[:, :6]).all()
                and (rows[:, :6] < high).all()
                and (np.linalg.norm(rows[:, 6:], axis=1) < self.spin_max).all())

    def mix(self, rng, x):
        """Retry the same group. Feasibility is independent of which row is emitted."""
        for trial in range(1, ATTEMPTS + 1):
            axes = contrasts(rng)
            angle = rng.uniform(np.pi / 3, 2 * np.pi / 3)
            weights = rotation(axes, angle)
            if self.admissible(weights @ x):
                return weights, trial, 0
        for halves in range(1, 33):
            weights = rotation(axes, angle * 2.**-halves)
            if self.admissible(weights @ x):
                return weights, trial, halves
        raise RuntimeError("No feasible rotation for the selected group")

    def issue(self, seed, game, point):
        key = address(seed, game, point)
        rng = np.random.default_rng([2030, *key])
        group = self.groups[rng.integers(len(self.groups))]
        x = self.x[group]
        transform, tries, halves = self.mix(rng, x)
        weights = transform[rng.integers(GROUP)]
        vector = weights @ x
        if not self.admissible(vector[None]) or np.any(np.all(vector == self.x, axis=1)):
            raise RuntimeError("Degenerate synthetic launch")
        # Lossless integer packing within Python. The address, not a measurement ID,
        # identifies this state's reset. Never use it for historical roster lookup.
        identity = (1 << 96) | (seed << 64) | (game << 32) | point
        shot = dict(id=identity, **dict(zip(FIELDS, vector.tolist(), strict=True)))
        return dict(schema=SCHEMA, seed=seed, game=game, point=point,
                    calibration_sha256=self.calibration, source_ids=self.ids[group].tolist(),
                    weights=weights.tolist(), proposals=tries, halvings=halves, shot=shot,
                    physical_sha256=fingerprint(shot))

    def verify(self, receipt):
        replay = self.issue(receipt["seed"], receipt["game"], receipt["point"])
        if canonical(receipt) != canonical(replay):
            raise ValueError("Synthetic launch receipt differs from reissue")
        return replay["shot"]


def load():
    calibration = json.loads(CALIBRATION.read_bytes())
    if digest(calibration) != CALIBRATION_DIGEST:
        raise ValueError("CL2030 calibration mismatch")
    return Openings(calibration)


CALIBRATION_DIGEST = "3212338fe3a1ff5de2a8624e584a1078cf2a3060482e34af7c394e6e846faafb"


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for field in ("seed", "game", "point"):
        parser.add_argument(field, type=int)
    a = parser.parse_args()
    print(json.dumps(load().issue(a.seed, a.game, a.point), allow_nan=False, indent=2))
