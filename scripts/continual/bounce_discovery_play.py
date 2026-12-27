"""CL1812. Independent simulated cameras for each direct motor on new starts."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import bounce_discovery_fit as learn
from .paired_departure import trial, old

ROOT = learn.ROOT
FIT = ROOT / "fit.json"
FIRST = 181201
JS = Path(__file__).with_suffix(".cjs")
MODES = ("prior", "active", "frozen", "average")
INDICES = (*range(20), *range(24, 28))


def curves(i):
    """A fast, slower or mixed response blended with a damped second mode."""
    rng = np.random.default_rng(1812500 + i)
    slow = np.full((3, 1), i % 4 == 2)
    if i % 4 == 3:
        slow[(i//4) % 3] = True

    def response(frequency, lag, damping):
        t = frequency * np.maximum(0., np.arange(1, 10) - lag)
        k = np.sqrt(1 - damping**2)
        return 1 - np.exp(-t*damping) * (np.cos(t*k) + damping*np.sin(t*k)/k)

    size = (3, 1)
    arm = response(np.where(slow, rng.uniform(.68, 1.08, size), rng.uniform(1.3, 2.3, size)),
                   np.where(slow, rng.uniform(.74, 1.6, size), rng.uniform(.03, .6, size)),
                   rng.uniform(.44, .95, size))
    second = response(rng.uniform(.92, 2.66, size), rng.uniform(.2, 1.62, size), rng.uniform(.24, .66, size))
    arm += rng.uniform(.14, .36, size) * (second - arm)
    arm[:, -1] = 1.
    return [arm.tolist(), arm.tolist()]


def profile(i):
    rng = np.random.default_rng(1812100+i)
    return ((-1)**(i+i//4) * rng.uniform(.7, 3.8), int(rng.integers(216, 261)),
            (rng.uniform(-.008, .008), rng.uniform(-.008, .008), rng.uniform(-2.8, 2.8)),
            rng.uniform(.001, .024), None if i >= 24 else (.78, .80, .78, .80, .62)[i//4])


def launch(seed):
    rng = np.random.default_rng(1812200 + seed)
    return rng.uniform(-.045, .045), np.r_[rng.uniform(-8., 8.), rng.uniform(-4., 4., 2)]


@contextmanager
def config(mode):
    fit = json.loads(FIT.read_bytes())

    def policy():
        name = "average" if mode == "average" else "individual"
        return np.array(dict(w=fit[name]["weights"], generic=fit["generic"] if name == "average" else None),
                        dtype=object)

    with (patch.multiple(trial, ROOT=ROOT, FIRST=FIRST, JS=JS, MODES=MODES,
                         curves=curves, profile=profile, launch=launch, policy=policy,
                         select=lambda which, key: which != "prior"), patch.object(old, "ROOT", ROOT)):
        yield


def inputs():
    return [*old.inputs(), Path(__file__), JS, FIT, Path(learn.__file__), Path(learn.motor.__file__),
            ROOT/"PROTOCOL.md", ROOT/"PLAY.md", JS.with_name("joint_moments.cjs"),
            JS.with_name("camera_brake.cjs"), JS.with_name("execution_memory.cjs")]


def main(a, b):
    paths = inputs()
    pins = old.src.pins(paths)
    for i in INDICES:
        if not a <= i < b:
            continue
        for mode in MODES if i < 24 else ("select",):
            if (ROOT / f"cost-{mode}-{i}.json").exists():
                continue
            with config(mode):
                trial.generate(i, mode, pins)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
