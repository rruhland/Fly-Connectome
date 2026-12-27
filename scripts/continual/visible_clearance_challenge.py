"""CL1853. Same memory and motors on earlier CL1820 preparations."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import visible_clearance_score as original
from .visible_clearance_play import ROOT, trial, old, governor, pair, films
from .arm_kernel_action import sessions

PLAN = ROOT/"CHALLENGE.md"
LOCK = "aa6164a8f1239773e2dd66d597ee51a6fae7e385868fc293adfe5e4c899229c8"
FOLDER = ROOT/"varied"
PILOT = ROOT/"play.json.gz"


def inputs():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    return [*original.inputs(), PLAN, PILOT, Path(__file__), Path(original.__file__), *sessions.inputs()]


@contextmanager
def config(i, fit):
    policy = dict(w=fit["base"], generic=fit["taps"].tolist())
    with (sessions.config("varied", i, "reset", None), patch.object(old, "ROOT", FOLDER),
          patch.multiple(trial, ROOT=FOLDER, JS=governor.JS, policy=lambda: np.array(policy, dtype=object))):
        yield


def main():
    pilot = pair.read(PILOT)
    assert not pilot["passes"] and films.src.pins(list(map(Path, pilot["pins"]))) == pilot["pins"]
    pins = films.src.pins(inputs())
    fit = governor.screen.weights()
    FOLDER.mkdir(exist_ok=True)
    for i in range(24):
        cost = FOLDER/f"cost-active-{i}.json"
        if not cost.exists():
            with config(i, fit):
                trial.generate(i, "active", pins)


if __name__ == "__main__":
    main()
