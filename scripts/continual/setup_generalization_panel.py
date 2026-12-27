"""CL1889. Evaluator-only coupled development films with stable and switched releases."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import short_flight as source

ROOT = Path("artifacts/cl1889_setup_generalization")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "a7fc341dd0eddf2d1ccee6ec1df16c877e981a313aad5a078101a17cc84dca55"
FIRST = 188901


def identity(i):
    g, t = divmod(i, 6)
    return 2*g+int(g < 4 and t in (2, 3))


def profile(i):
    key = identity(i)
    u = np.random.default_rng(1889100+key).uniform
    draw = np.random.default_rng(1889200+i)
    angle = (-1)**(key//2+key)*u(.9, 3.4)+draw.uniform(-.4, .4)
    mount = (*u(-.008, .008, 2), u(-2.6, 2.6))
    return (angle, int(draw.integers(174, 249)), mount, u(.002, .024),
            u(.50, .62) if i < 36 else None)


def curves(i):
    key = identity(i)
    return source.old.curves(960+4*(key//2)+2*(key%2))


def launch(i):
    g, t = divmod(i, 6)
    u = np.random.default_rng(1889300+i).uniform
    return u(-.06, .06), np.r_[(-1)**(g+int(t in (2, 3)))*u(18., 28.), u(-4., 4., 2)]


def index(i):
    return i%24 if i < 36 else i-12


def path(i):
    return ROOT/str(i//24)/f"{source.fresh.mode(index(i))}-{index(i)}.json.gz"


@contextmanager
def config(i):
    j = index(i)
    mode = source.fresh.mode(j)
    def selected(k):
        assert j == k
        return i
    with (patch.multiple(source.sessions.study, FIRST=FIRST+i-j, slot=lambda k:k,
                         curves=lambda k:curves(selected(k)), profile=lambda k:profile(selected(k)),
                         launch=lambda seed:launch(i), group=lambda k:(selected(k)//6)%4),
          source.sessions.base.config(j, mode, path(i).parent),
          patch.multiple(source.trial, JS=source.old.JS,
                         policy=lambda:np.array(source.law("online"), dtype=object))):
        yield j


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    pins = source.films.src.pins([*source.inputs(), PLAN, Path(__file__), Path(source.__file__)])
    for i in range(38):
        dest = path(i)
        dest.parent.mkdir(exist_ok=True)
        if dest.with_name("cost-"+dest.name.removesuffix(".gz")).exists():
            continue
        with config(i) as j:
            source.trial.generate(j, source.fresh.mode(j), pins)


if __name__ == "__main__":
    main()
