"""CL1818. Responsive cameras, separate new starts, same assignment per motor."""
from contextlib import contextmanager
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import bounce_discovery_play as donor
from .bounce_discovery_play import trial, old
from .cycle_reserve_train import ROOT, FIT, DONOR, motor, data

FIRST = 181801
JS = Path(__file__).with_suffix(".cjs")
MODES = ("prior", "average", "active", "zero", "constant", "reverse", "frozen")
INDICES = (*range(16), *range(24, 28))


def profile(i):
    rng = np.random.default_rng(1818100+i)
    return ((-1)**(i+i//4)*rng.uniform(.7, 3.8), int(rng.integers(216, 261)),
            (rng.uniform(-.008, .008), rng.uniform(-.008, .008), rng.uniform(-2.8, 2.8)),
            rng.uniform(.001, .024), None if i >= 24 else (.62 if i in (12, 14) else (.78, .80)[(i+i//4)%2]))


def curves(i):
    return donor.curves(6000+i)


@contextmanager
def config(mode):
    fit = json.loads(FIT.read_bytes())
    initial = json.loads(DONOR.read_bytes())

    def policy():
        if mode == "average":
            return np.array(dict(w=initial["average"]["weights"], generic=initial["generic"]), dtype=object)
        control = "active" if mode in ("frozen", "select") else mode
        return np.array(dict(w=fit["weights"], generic=fit["generic"], reserve=control), dtype=object)

    with (patch.multiple(trial, ROOT=ROOT, FIRST=FIRST, JS=JS, MODES=MODES,
                         curves=curves, profile=profile, launch=donor.launch, policy=policy,
                         select=lambda which, key: which != "prior"), patch.object(old, "ROOT", ROOT)):
        yield


def inputs():
    return [*donor.inputs(), Path(__file__), Path(motor.__file__), Path(donor.__file__),
            JS, FIT, ROOT/"PROTOCOL.md", ROOT/"PLAY.md"]


def main(a, b):
    fit = json.loads(FIT.read_bytes())
    assert data.pins(map(Path, fit["pins"])) == fit["pins"]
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
