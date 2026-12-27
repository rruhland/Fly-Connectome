"""CL1863. New responsive counterfactuals. Keep evaluation separate from memory."""
from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import table_observer, visible_clearance_challenge as original
from .visible_clearance_challenge import governor, sessions, trial, old, films, pair
from . import arc_balance_score as archive

ROOT = Path("artifacts/cl1863_arc_choice")
MODES = ("landing", "governed")
FIRST = 186301
SLOTS = (*range(24), *range(24,28))


def setup(i):
    g,k = divmod(i,4)
    switch = k==2
    body = 2*g+int(switch and g not in (0,3))
    weak = (g in (3,5)) ^ (switch and g not in (1,4))
    rng = np.random.default_rng(1863100+body)
    surface = np.random.default_rng(1863300+2*g+int(weak))
    level = surface.uniform(.604,.666) if weak else surface.uniform(.748,.818)
    release = np.random.default_rng(1863200+i)
    grip = (-1)**g*rng.uniform(.90,3.40)+release.uniform(-.52,.52)
    mount = (*rng.uniform(-.008,.008,2),rng.uniform(-2.5,2.5))
    return (grip, int(release.integers(207,265)), mount, rng.uniform(.002,.024),
            level if i<24 else None)


def response(i):
    g,k = divmod(i,4)
    body = 2*g+int(k==2 and g not in (0,3))
    u = np.random.default_rng(1863400+body).uniform
    shape = (3,1)
    slow = np.full(shape, g in (1,3,5))
    if body%2:
        slow = ~slow
    slow[(body+1)%3] ^= g in (2,4,5)
    def damp(rate, lag, z):
        t = rate*np.maximum(0., np.arange(1.,10.)-lag)
        v = np.sqrt(1.-z*z)
        return 1.-np.exp(-z*t)*(np.cos(v*t)+z*np.sin(v*t)/v)
    step = damp(np.where(slow,u(.69,1.09,shape),u(1.34,2.13,shape)),
                np.where(slow,u(.75,1.55,shape),u(.06,.56,shape)),u(.44,.9,shape))
    step += u(.15,.39,shape)*(damp(u(.82,2.62,shape),u(.17,1.56,shape),u(.22,.71,shape))-step)
    step[:,-1] = 1.
    return [step.tolist()]*2


def launch(seed):
    u = np.random.default_rng(1863600+seed).uniform
    return u(-.06,.06), np.r_[u(-11.,11.),u(-4.,4.,2)]


def inputs():
    return [ROOT/"PROTOCOL.md", Path(__file__), *original.inputs(), Path(original.__file__),
            Path(table_observer.__file__), archive.ROOT/"results.json.gz"]


def mode(i):
    return "active" if i<24 else "select"


@contextmanager
def config(i, kind, fit):
    policy = dict(w=fit["base"], generic=fit["taps"].tolist())
    changes = dict(JS=governor.JS, policy=lambda:np.array(policy,dtype=object)) if kind=="governed" else {}
    with (patch.multiple(sessions.study, FIRST=FIRST, curves=response, profile=setup, launch=launch,
                         group=lambda j:(j//4)%4),
          sessions.base.config(i,mode(i),ROOT/kind), (patch.multiple(trial,**changes) if changes else nullcontext())):
        yield


def main():
    pins = films.src.pins(inputs())
    fit = governor.screen.weights()
    for kind in MODES:
        (ROOT/kind).mkdir(exist_ok=True)
    for i in SLOTS:
        for kind in MODES:
            if (ROOT/kind/f"cost-{mode(i)}-{i}.json").exists():
                continue
            with config(i,kind,fit):
                trial.generate(i,mode(i),pins)


if __name__=="__main__":
    main()
