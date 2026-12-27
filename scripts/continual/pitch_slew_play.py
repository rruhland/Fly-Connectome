"""CL1827. Paired responsive simulated first drops on new actuator and camera draws."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import pitch_slew_screen as screen
from .pitch_slew_fit import study, old, trial, ROOT, FIT, original

FIRST = 182701
JS = Path(__file__).with_suffix(".cjs")
MODES = ("prior", "phase", "shared", "axis", "shift", "frozen")
INDICES = (*range(12), *range(24,28))


def profile(i):
    rng = np.random.default_rng(1827100+i)
    return ((-1)**(i+i//4)*rng.uniform(.7, 3.8), int(rng.integers(216, 261)),
            (rng.uniform(-.008, .008), rng.uniform(-.008, .008), rng.uniform(-2.8, 2.8)),
            rng.uniform(.001, .024), None if i >= 24 else (.62 if i in (8, 10) else (.78, .80)[(i+i//4)%2]))


def curves(i):
    return study.donor.curves(15000+i)


def choices():
    fit = original.weights()
    return {key:dict(w=fit["base"], generic=fit["taps"].tolist(), slew=setting)
            for key, setting in screen.roles().items()}


@contextmanager
def config(mode, settings):
    def policy():
        name = "shared" if mode == "select" else mode
        return np.array(settings[name], dtype=object)
    with (patch.multiple(trial, ROOT=ROOT, FIRST=FIRST, JS=JS, MODES=MODES,
                         curves=curves, profile=profile, launch=study.donor.launch, policy=policy,
                         select=lambda which, key: which != "prior"), patch.object(old, "ROOT", ROOT)):
        yield


def inputs():
    return [*screen.fit.inputs(), JS, FIT, ROOT/"PLAY.md", Path(__file__), Path(screen.__file__),
            JS.with_name("cycle_reserve_govern.cjs")]


def main(a, b):
    settings = choices()
    pins = old.src.pins(inputs())
    for i in INDICES:
        if not a <= i < b:
            continue
        for mode in MODES if i < 24 else ("select",):
            if (ROOT / f"cost-{mode}-{i}.json").exists():
                continue
            with config(mode, settings):
                trial.generate(i, mode, pins)


if __name__ == "__main__":
    main(*map(int, sys.argv[1:]))
