"""CL1828. Prespecified responsive camera roster for the achieved-rate follow-up."""
from contextlib import contextmanager
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy.special  # pre-load before deep legacy simulator imports

from . import wrist_reversal_transfer as transfer
from .wrist_reversal_room import ROOT, MODEL, old, pair, previous, screen, src
from .context_reuse_play import base, study, trial

JS = Path(__file__).with_suffix(".cjs")
INDICES = (*range(12), 48, 49)
ROLES = ("landing", "timed")


def profile(i):
    u = np.random.default_rng(1828100+i).uniform
    angle = (-1)**i*u(.7, 3.25)
    height = int(u(216, 266))
    pose = (u(-.008, .008), u(-.008, .008), u(-2.7, 2.7))
    return angle, height, pose, u(.002, .023), (.61, .64, .67)[i % 3]


def response(i):
    u = np.random.default_rng(1828200+i).uniform
    s = (3, 1)
    slow = np.full(s, i % 4 < 2)
    if i >= 4:
        slow[(i+i//4) % 3] ^= True

    def wave(rate, lag, z):
        t = rate*np.maximum(0., np.arange(1, 10)-lag)
        v = np.sqrt(1.-z*z)
        return 1.-np.exp(-z*t)*(np.cos(t*v)+z*np.sin(t*v)/v)

    a = wave(np.where(slow, u(.68, 1.08, s), u(1.27, 2.19, s)),
             np.where(slow, u(.71, 1.65, s), u(.03, .56, s)), u(.45, .92, s))
    a += u(.10, .35, s)*(wave(u(.92, 2.7, s), u(.18, 1.58, s), u(.24, .65, s))-a)
    a[:, -1] = 1.
    return [a.tolist()]*2


def launch(seed):
    u = np.random.default_rng(1828300+seed).uniform
    return u(-.054, .054), np.r_[u(-10., 10.), u(-4., 4., 2)]


def inputs():
    return [*transfer.room.inputs(), MODEL, transfer.RESULT, ROOT/"RESPONSIVE.md", JS, Path(__file__),
            Path(transfer.room.__file__), Path(transfer.__file__)]


@contextmanager
def config(i, role, w):
    mode = previous.mode(i)
    with (patch.multiple(study, FIRST=182801, group=lambda j:(j+j//4) % 4,
                         curves=response, profile=profile, launch=launch),
          base.config(i, mode, ROOT/role)):
        if role == "timed":
            original = trial.policy().tolist()
            cell = dict(original, timing=dict(w=w.tolist(), knots=transfer.room.KNOTS))
            with patch.multiple(trial, JS=JS, policy=lambda:np.array(cell, dtype=object)):
                yield
        else:
            assert role == "landing"
            yield


def main():
    d = pair.read(transfer.RESULT)
    assert d["advance"] and src.pins(list(map(Path, d["pins"]))) == d["pins"]
    pins = src.pins(inputs())
    w, _ = transfer.load()
    for i in INDICES:
        for role in ROLES:
            path = ROOT/role
            path.mkdir(exist_ok=True)
            mode, slot = previous.mode(i), study.slot(i)
            if (path/f"cost-{mode}-{slot}.json").exists():
                continue
            with config(i, role, w):
                trial.generate(slot, mode, pins)


if __name__ == "__main__":
    main()
