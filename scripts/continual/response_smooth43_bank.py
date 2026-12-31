"""CL2043. Practice with two arm assumptions and histories from each first offer."""
import argparse
from pathlib import Path
from time import process_time
from unittest.mock import patch

import numpy as np

from . import response_rate39_bank as prior

ROOT = Path("artifacts/cl2043_response_smooth")
SPLIT = {"pilot": (430100, 16), "practice": (430300, 192), "screen": (430800, 64)}
BODIES = ("train", "desk")
TICKS = 60


def read(name, body):
    with np.load(ROOT/f"{name}-{body}.npz", allow_pickle=False) as saved:
        return prior.Bank(**{k: saved[k] for k in prior.Bank.__annotations__})


def build(name, body):
    base, count = SPLIT[name]
    static = np.load(prior.dev.STATIC, allow_pickle=False)["params"]
    skills = prior.live.prior
    initial = skills.player("curve")
    seed, release, arm, reading, weights, state = [], [], [], [], [], []
    for i in range(count):
        key = base+i
        p = prior.launches(key, 9, body)
        k = prior.profile(key, body)
        with patch.object(prior.dev, "STUDY", base):
            first = prior.original.episode(p[0], k, i, 0, initial.weights(), initial.estimate().values(),
                                           static, 0., prior.nominal())
        learned = skills.advance(skills.player("curve"), dict(reading=first["reading"]))
        reading.append((first["active"], first["reading"] is not None))
        seed.extend([key]*8)
        release.extend(p[1:])
        arm.extend([k if k is not None else np.zeros((3, 3, 11))]*8)
        weights.extend([learned.weights()]*8)
        state.extend([learned.estimate().values()]*8)
    rng = np.random.default_rng([base, 43])
    n = len(seed)
    ix = rng.random((count, 8)).argsort(axis=1).argsort(axis=1)
    cold = (ix < 2).ravel()
    w, x = np.array(weights), np.array(state)
    w[cold] = initial.weights()
    x[cold] = initial.estimate().values()
    noise = rng.normal(0., 1.15, (n, TICKS))
    noise[rng.random(noise.shape) < .12] = np.nan
    data = prior.Bank(np.array(release), np.array(arm), w, x, np.zeros(n), cold, np.array(seed),
                      rng.integers(23, 52, n), rng.uniform(.96, 1.04, n), noise,
                      rng.normal(0., .95, (n, TICKS)))
    return dict(**vars(data), evidence=np.array(reading))


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("name", choices=SPLIT)
    arg.add_argument("--record", action="store_true")
    args = arg.parse_args()
    prior.dev.locked()
    for body in BODIES:
        start = process_time()
        data = build(args.name, body)
        path = ROOT/f"{args.name}-{body}.npz"
        if args.record and not path.exists():
            with path.open("xb") as stream:
                np.savez_compressed(stream, **data)
        with np.load(path, allow_pickle=False) as saved:
            for k, v in data.items():
                np.testing.assert_array_equal(v, saved[k])
        print(args.name, body, data["evidence"].sum(0), "CPU s", round(process_time()-start, 3),
              flush=True)


if __name__ == "__main__":
    main()
