"""CL1820. Generate both potential motions from a matched passive preparation."""
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from . import context_reuse_fit as fit, repeat_land_score as base
from .context_reuse_fit import ROOT, FIT, motor
from .repeat_land_score import trial, study, old, src

JS = Path(__file__).with_suffix(".cjs")
PANELS = ("original", "varied")
MOTORS = ("reset", "always")


def varied(i):
    """Six A,A,B,A histories with distinct preparation poses."""
    group, slot = divmod(i, 4)
    # Vary the response only on histories 2,3,4,5 and the ball only on 0,1,4,5.
    change = slot == 2
    arm = 2*group+int(change and group >= 2)
    ball = (group % 2) ^ int(change and group not in (2, 3))
    rng = np.random.default_rng(1820100+group)
    angle = (-1)**group*rng.uniform(.95, 3.05)+(-.54, .49, -.24, .12)[slot]
    pos = (*rng.uniform(-.008, .008, 2), rng.uniform(-2.5, 2.5))
    age = rng.uniform(.002, .023)
    height = int(np.random.default_rng(1820200+i).integers(207, 263))
    return arm, (angle, height, pos, age, (.63, .77)[ball])


def response(i):
    arm, _ = varied(i)
    rng = np.random.default_rng(1820300+arm)
    u = rng.uniform

    def wave(rate, lag, z):
        t = rate*np.maximum(0., np.arange(1, 10)-lag)
        v = np.sqrt(1.-z*z)
        return 1.-np.exp(-z*t)*(np.cos(t*v)+z*np.sin(t*v)/v)

    s = (3, 1)
    slow = np.full(s, arm % 4 in (0, 3))
    if arm >= 8:
        slow[arm % 3] ^= True
    a = wave(np.where(slow, u(.68, 1.07, s), u(1.28, 2.18, s)),
             np.where(slow, u(.73, 1.66, s), u(.05, .57, s)), u(.45, .93, s))
    a += u(.14, .36, s)*(wave(u(.9, 2.6, s), u(.14, 1.7, s), u(.24, .65, s))-a)
    a[:, -1] = 1.
    return [a.tolist()]*2


def launch(seed):
    u = np.random.default_rng(1820400+seed).uniform
    return u(-.056, .056), np.r_[u(-10., 10.), u(-4., 4., 2)]


def root(panel, i, role):
    if panel == "original" and role == "reset":
        return base.folder(i)
    return ROOT/f"{panel}-{role}-{i//24}"


def mode(i):
    return "select" if i >= 48 else "active"


def source(panel, i, role):
    return root(panel, i, role)/f"{mode(i)}-{study.slot(i)}.json.gz"


def inputs():
    return [*study.inputs(), FIT, JS, fit.PROTOCOL, Path(__file__), Path(base.__file__),
            Path(fit.__file__), Path(motor.__file__)]


def load():
    data = json.loads(FIT.read_bytes())
    assert src.pins(list(map(Path, data["pins"]))) == data["pins"]
    return np.asarray(data["w"])


@contextmanager
def config(panel, i, role, w):
    assert panel in PANELS and role in MOTORS
    updates = {} if panel == "original" else dict(
        FIRST=182001, launch=launch, profile=lambda j:varied(j)[1],
        curves=response, group=lambda j:(j//4) % 4)
    change = {} if role == "reset" else dict(
        JS=JS, policy=lambda:np.array(dict(w=w.tolist(), centers=motor.CENTERS), dtype=object))
    with (patch.multiple(study, **updates) if updates else nullcontext(),
          base.config(i, mode(i), root(panel, i, role)),
          patch.multiple(trial, **change) if change else nullcontext()):
        yield


def generate(panel, start, end):
    w = load()
    pins = src.pins(inputs())
    for i in range(start, end):
        for role in MOTORS:
            if panel == "original" and role == "reset":
                continue
            dst = root(panel, i, role)
            dst.mkdir(exist_ok=True)
            if (dst/f"cost-{mode(i)}-{study.slot(i)}.json").exists():
                continue
            with config(panel, i, role, w):
                trial.generate(study.slot(i), mode(i), pins)


if __name__ == "__main__":
    generate(sys.argv[1], *map(int, sys.argv[2:]))
