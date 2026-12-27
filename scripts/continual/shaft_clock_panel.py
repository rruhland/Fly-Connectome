"""CL1904. Paired optical histories with changing camera latency."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import blade_reaction, short_flight as prior, sliding_drop

ROOT = Path("artifacts/cl1904_shaft_clock")
PLAN = ROOT/"PROTOCOL.md"
LOCK = "cc543c4b020d4ff6eb1f3abfe65b191ab80c33de0cd9b368a8533c203f7f6ab1"
CONDITIONS = ("control", "reaction")
FIRST = 190401


def profile(i):
    g,j = divmod(i, 5)
    u = np.random.default_rng(1904100+g).uniform
    v = np.random.default_rng(1904200+i)
    angle = (-1)**g*u(1.4,3.1)+v.uniform(-.4,.4)
    mount = (*u(-.008,.008,2), u(-2.5,2.5))
    age = (-.005,.025)[int((g%2 == 1) ^ (j in (2,3)))]
    material = None if i>=24 else (.62,.78,.76,.6)[g]
    return angle,int(v.integers(207,259)),mount,age,material


def curves(i):
    return prior.old.curves(860+4*(i//5))


@contextmanager
def branch(i, kind):
    previous = sliding_drop.Ball.move
    def move(self, dt, gravity, before, frame, t):
        count, v = len(self.hits), self.velocity.copy()
        previous(self, dt, gravity, before, frame, t)
        if count < len(self.hits) and kind == "reaction":
            if gravity:
                v[2] -= 9.81/600
            impulse = (self.velocity-v) @ frame.rotation[:,2]
            assert self.rig.blade_gain == .65
            self.hits[-1]["reaction"] = blade_reaction.react(self.flex.modes, impulse, self.elasticity)

    with (patch.multiple(prior.sessions.study, FIRST=FIRST, profile=profile,
                         curves=curves, group=lambda j:(j//5)%4, slot=lambda j:j, launch=prior.fresh.launch),
          prior.sessions.base.config(i, prior.fresh.mode(i), ROOT/kind),
          patch.multiple(prior.trial, JS=prior.old.JS, policy=lambda:np.array(prior.law("online"), dtype=object)),
          patch.object(sliding_drop.Ball, "move", move)):
        yield


def main():
    assert sha256(PLAN.read_bytes()).hexdigest() == LOCK
    files = [*prior.inputs(), PLAN, Path(__file__),
             *(Path(m.__file__) for m in (prior, sliding_drop, sliding_drop.physics, blade_reaction))]
    pins = prior.films.src.pins(files)
    for i in (*range(20), 24, 25):
        mode = prior.fresh.mode(i)
        for k in CONDITIONS:
            (ROOT/k).mkdir(exist_ok=True)
            if not (ROOT/k/f"cost-{mode}-{i}.json").exists():
                with branch(i, k):
                    prior.trial.generate(i, mode, pins)


if __name__ == "__main__":
    main()
