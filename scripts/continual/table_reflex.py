"""CL541. Reuse the incoming-to-action relation without any departure examples."""
from pathlib import Path
import sys
import numpy as np
from . import wrist_exchange as job
from .wrist_exchange import study, prior

ROOT = Path('artifacts/cl541_table_reflex')
DATA = Path('artifacts/cl166_impact_readout/observations.npz')
ROLES = ('wins', 'shuffle', 'faults')
PILOT = (0, 3)


def rows(data, groups, won):
    m = np.isin(data['a'], groups) & (data['won'] == won)
    group, v, n, u = (data[k][m] for k in ('a', 'incoming', 'n', 'velocity'))
    speed = np.linalg.norm(v, axis=1)
    if not np.isfinite([v, n, u]).all() or (speed <= 0).any():
        raise ValueError('Expected readable table approach')
    return group, speed, v[:, 0]/speed, n[:, 0], np.sum(u*n, axis=1)/speed


def fit(data, role, groups=(0, 1, 2)):
    group, speed, x, y, d = rows(data, groups, role != 'faults')
    if role == 'shuffle':
        rng = np.random.default_rng(541)
        strata = group*100 + np.floor(2*speed).astype(int)
        for k in np.unique(strata):
            x[strata == k] = rng.permutation(x[strata == k])
    return np.array([[np.median(d)], [x@y/(x@x)]])


class Player(study.snapshot.reciprocal.Player):
    def update(self, observed):
        self.deadline, _, v = observed
        self.scale = max(.25, np.linalg.norm(v))
        # Express the two learned action channels in the initial tool frame.
        transverse = v-self.axis*(self.axis@v)
        self.cue = (transverse+self.axis*self.scale)[None, :]


def transform(role, make, *args):
    step = make(role if role in ('cold', 'frozen') else 'online', *args)
    bus = step.__self__
    old = bus.player
    with np.load(DATA, allow_pickle=False) as data:
        effect = fit(data, role)
    bus.player = Player(old.arm, bus.limits, old.model, effect, old.learn)
    bus.player.flight = prior.job.Exposure(bus.player.flight)
    return step


if __name__ == '__main__':
    job.run(int(sys.argv[1]), ROOT, ROLES, transform, (Path(__file__), DATA))
