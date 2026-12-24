"""CL957. Transfer only steering statistics between changes in ball and tool."""
from contextlib import contextmanager
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

from . import shaft_learning as trial
from .shaft_learning import job, prior

ROOT = Path('artifacts/cl957_shaft_transfer')
CAL = ROOT/'calibration.json.gz'
ROLES = ('broad', 'locked', 'reset', 'original', 'center')
Base = trial.Steering


def offers(g):
    for j in range(5):
        idx = (j+g)%4
        key = dict(seed=95701+g*5+j, sign=(0, 1, -1)[(j+2*g)%3], flex=bool(idx//2),
                   mode='slow' if g in (0, 2) else 'roll', swap=False)
        angle = (-2.25, .75, 2.25, -.75)[(j+2*g)%4]
        yield key, (.74, .83)[idx%2] if j<4 else None, angle, j


def jobs(g):
    data = job.sim.play.read(CAL)
    for key, level, angle, j in offers(g):
        i = 5*g+j
        r = data['records'][i]
        assert r['seed'] == key['seed']
        yield (key, level, angle, j, r['tilt']['estimate']), (r, data['predictions'][i]['local'])


def archive():
    xx, xy = .038**2, 0.
    for g in range(4):
        for r in job.sim.play.read(trial.ROOT/f'part-{g}.json.gz'):
            if r['role'] == 'broad':
                for t in r['trace']:
                    label = t['steering']['lesson']
                    if label:
                        xx += label['position']**2
                        xy += label['position']*label['target']
    return xx, xy


def stream(initial):
    memory = list(initial)

    class Transfer(Base):
        def __init__(self, role, origin):
            super().__init__(role, origin)
            if role in ('broad', 'locked'):
                self.policy_xx, self.policy_xy = memory if role == 'broad' else initial

        def update(self, *args):
            if self.role in ('original', 'locked'):
                return
            label = super().update(*args)
            if self.role == 'broad':
                memory[:] = self.policy_xx, self.policy_xy
            return label

    return Transfer


@contextmanager
def experiment():
    with patch.multiple(job.room, offers=offers, jobs=jobs, CAL=CAL), \
            patch.multiple(job, ROOT=ROOT, STATE=prior.STATE, ROLES=ROLES, bind=trial.bind), \
            patch.multiple(trial, ROLES=ROLES, Steering=stream(archive())):
        yield


if __name__ == '__main__':
    if sys.argv[1] == 'prepare':
        start = process_time()
        with patch.object(job.room, 'offers', offers):
            job.sim.play.save(CAL, job.room.collect())
        print('CPU', process_time()-start)
    else:
        with experiment():
            trial.generate(int(sys.argv[1]))
