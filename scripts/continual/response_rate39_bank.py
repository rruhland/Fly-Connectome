"""CL2039. Simulated personal evidence from a single ordinary activation per setup."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import pitch_timing35_run as original
from .pitch_timing35_run import dev, live, delivery

ROOT = Path("artifacts/cl2039_response_rate")
GROUPS = delivery.GROUPS
SPLIT = {"pilot": (390100, 16, 8), "practice": (390300, 384, 8), "screen": (390800, 96, 6)}
TICKS = 42


def profile(seed, variant="train"):
    """Synthetic response in counts per requested count. Never an actor input."""
    k = nominal()
    rng = np.random.default_rng([seed, 39])
    if variant == "desk":
        return None
    if variant == "train":
        opening = rng.uniform(-1., 1.)+rng.uniform(-.15, .15, 3)
        common = rng.uniform(-.12, .12)
        gain = rng.uniform(.94, 1.06, 3)
    elif variant == "test":
        # A different correlation pattern, with a slightly more uncertain wrist.
        delta = rng.uniform(-1., 1.)
        pitch = rng.uniform(-.22, .22)
        opening = delta+np.array([pitch, -.75*pitch, 1.4*pitch])
        common = rng.uniform(-.16, .16, 3)
        gain = rng.uniform(.92, 1.08, 3)
    else:
        raise ValueError(variant)
    shift = np.zeros((3, 3))+common
    shift[2] += opening
    result = np.zeros((3, 3, 11))
    for kind in range(3):
        for axis in range(3):
            ref = k[min(kind, 1), axis]
            curve = np.interp(np.arange(11)+shift[kind, axis], np.arange(-1, 11), np.r_[0., ref])
            curve[-1] = ref[-1]
            result[kind, axis] = gain[axis]*curve
    assert (result[:, :, -1] == result[:1, :, -1]).all()
    return result


_CACHE = None


def nominal():
    global _CACHE
    if _CACHE is None:
        _CACHE = np.array(delivery.read(delivery.fit.FIT)["kernels"]["same"][:2])
    return _CACHE


def launches(seed, n, variant="train"):
    p = delivery.worlds.earlier.make(np.random.default_rng(seed), GROUPS[seed % 4], n)
    if variant != "desk":
        p[:, 106] = 0.
    return p


@dataclass
class Bank:
    params: np.ndarray
    kernels: np.ndarray
    weights: np.ndarray
    state: np.ndarray
    timing: np.ndarray
    dropped: np.ndarray
    seed: np.ndarray
    delay: np.ndarray
    scale: np.ndarray
    noise: np.ndarray
    lateral: np.ndarray

    def take(self, selection):
        return Bank(**{k: v[selection] for k, v in vars(self).items()})

    @classmethod
    def read(cls, name):
        with np.load(ROOT / (name+".npz"), allow_pickle=False) as z:
            return cls(**{k: z[k] for k in cls.__annotations__})


def build(name):
    root, rooms, offers = SPLIT[name]
    static = np.load(dev.STATIC, allow_pickle=False)["params"]
    seed, entries, laws, weights, states, times = [], [], [], [], [], []
    statuses = []
    original_actor = live.prior.player("curve")
    for i in range(rooms):
        key = root+i
        kernel = profile(key)
        params = launches(key, offers+1)
        actor = live.prior.player("curve")
        with patch.object(dev, "STUDY", root):
            row = original.episode(params[0], kernel, i, 0, actor.weights(), actor.estimate().values(),
                                   static, 0., nominal())
        actor = live.prior.advance(actor, {"reading": row["reading"]})
        statuses.append([row["active"], row["inferred"] is not None, row["reading"] is not None])
        entries.extend(params[1:])
        laws.extend([kernel]*offers)
        weights.extend([actor.weights()]*offers)
        states.extend([actor.estimate().values()]*offers)
        times.extend([row["inferred"] or 0.]*offers)
        seed.extend([key]*offers)
    n = len(seed)
    rng = np.random.default_rng([root, 71])
    dropped = np.zeros((rooms, offers), dtype=bool)
    selected = np.argsort(rng.random(dropped.shape), axis=1)[:, :2]
    np.put_along_axis(dropped, selected, True, axis=1)
    dropped = dropped.ravel()
    w, x, t = map(np.array, (weights, states, times))
    w[dropped] = original_actor.weights()
    x[dropped] = original_actor.estimate().values()
    t[dropped] = 0.
    noise = rng.normal(0., 1.15, (n, TICKS))
    noise[rng.random(noise.shape) < .035] = np.nan
    data = Bank(np.array(entries), np.array(laws), w, x, t, dropped, np.array(seed),
                rng.integers(23, 52, n), rng.uniform(.96, 1.04, n), noise,
                rng.normal(0., .95, (n, TICKS)))
    return dict(**vars(data), evidence=np.array(statuses))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SPLIT)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    start = process_time()
    dev.locked()
    data = build(args.name)
    path = ROOT / (args.name+".npz")
    if args.record and not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(path, allow_pickle=False) as saved:
        for key, values in data.items():
            np.testing.assert_array_equal(values, saved[key])
    print(args.name, data["evidence"].sum(axis=0), "CPU s", round(process_time()-start, 3))


if __name__ == "__main__":
    main()
