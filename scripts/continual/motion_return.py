"""CL1909. Equal initial conditions, fully responsive camera feedback."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np

from . import motor_rehearsal as fit, repeat_damping as old
from .repeat_damping import sessions, films, pair, fresh, trial, study

ROOT = Path("artifacts/cl1909_motion_return")
FIRST = 190901
ROLES = ("base",*fit.ROLES)
JS = Path(__file__).with_suffix(".cjs")
RESULT = ROOT/"results.json.gz"


def profile(i):
    g,j = divmod(i,6)
    u = np.random.default_rng(1909020+g).uniform
    level = (.62,.54)[g%2 ^ int(j in (2,3))]
    h = np.random.default_rng(1909500+i).integers(200,256)
    return ((-1)**g*u(.9,3.6),int(h),(u(-.008,.008),u(-.008,.008),u(-2.55,2.55)),
            u(.002,.024),level if i<24 else None)


def curves(i):
    return study.old.curves(4*(i//6)+1060)


def inputs():
    return [*old.inputs(),ROOT/"PROTOCOL.md",Path(__file__),JS,Path(fit.__file__),
            *(fit.fitpath(k) for k in fit.ROLES)]


def path(i,k):
    return ROOT/k/f"{fresh.mode(i)}-{i}.json.gz"


def policy(k):
    w = None if k=="base" else pair.read(fit.fitpath(k))["w"]
    return dict(study.law("online"),phaseWeights=w)


@contextmanager
def config(i,k):
    assert k in ROLES
    with (patch.multiple(sessions.study,FIRST=FIRST,curves=curves,profile=profile,
                         launch=fresh.launch,group=lambda j:(j//6)%4,slot=lambda j:j),
          sessions.base.config(i,fresh.mode(i),ROOT/k),
          patch.multiple(trial,JS=JS,policy=lambda:np.array(policy(k),dtype=object))):
        yield


def generate(parity):
    pins = films.src.pins(inputs())
    for i in range(parity,26,2):
        for k in ROLES:
            f = path(i,k)
            if f.with_name("cost-"+f.name.removesuffix(".gz")).exists():
                continue
            f.parent.mkdir(exist_ok=True,parents=True)
            with config(i,k):
                trial.generate(i,fresh.mode(i),pins)


if __name__=="__main__":
    generate(int(sys.argv[1]))
