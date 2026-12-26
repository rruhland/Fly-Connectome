"""CL1186. Store the optical lesson relative to the observed pitch during play."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import mixed_install as panel,pose_attribution as credit
from .mixed_install import play,desk

ROOT = Path('artifacts/cl1186_grip_pose_play')
ROLES = ('measured','reverse')


def path(g):
    return ROOT/f'part-{g}.json.gz'


class Memory(panel.Memory):
    def __init__(self,role):
        super().__init__(role)
        self.direction = {'measured':1,'reverse':-1}[role]
        self.observed = None

    def update(self,x,cue,lesson,origin):
        if self.observed is not None and lesson['adjusted'] is not None:
            delta = self.direction*(self.observed-sum(origin))
            lesson = dict(lesson,adjusted=lesson['adjusted']-delta)
        super().update(x,cue,lesson,origin)
        self.observed = None


@contextmanager
def setup(g):
    with panel.setup(g):
        original = play.episode
        @contextmanager
        def episode(engine,g,item,last,learner):
            trace = []
            def observe(header,sample):
                out = engine(header,sample)
                if sample is not None:
                    trace.append(dict(obs=dict(now=sample['now']),encoder=out['encoder'],
                                      effect=dict(n=out['effect']['n'],request=out['effect']['request'])))
                return out
            with original(observe,g,item,last,learner) as result:
                yield result
            learner.observed = credit.pose(trace)
            result[0]['observed_pitch'] = learner.observed
        with patch.multiple(play,ROOT=ROOT,ROLES=ROLES,Calibration=Memory,episode=episode):
            yield


if __name__=='__main__':
    g = int(sys.argv[1])
    with setup(g):
        play.generate(g)
