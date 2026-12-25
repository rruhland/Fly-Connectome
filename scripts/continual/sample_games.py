"""CL1062. Condition the response learner on one observed preparation sample."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch

from . import opening_sample as sample
from .opening_sample import live,ORDER,worker
from .body_games import game,ROLES

ROOT = Path('artifacts/cl1062_sample_games')


def observe(policy,ref,commands,encoders):
    policy.reader.likelihood = sample.evidence(policy.limits,ref,commands,encoders)


@contextmanager
def context():
    original = live.lessons
    records = []
    def preload(files):
        files.update((ROOT/'PROTOCOL.md',Path(__file__),Path(sample.__file__),sample.ROOT/'results.json',
                      live.ROOT/'PROTOCOL.md'))
        records.extend(sample.samples(files))
        return original(files)

    class Harness(live.Harness):
        def begin(self,sign):
            super().begin(sign)
            r = records[self.i]
            # Only the evaluator pairs the sample and game on the same drive.
            observe(self.policy,r['ref'],r['u'],r['q'][ORDER[self.i]])

    with patch.multiple(live,ROOT=ROOT,lessons=preload,Harness=Harness),live.context():
        yield


if __name__=='__main__':
    sys.setrecursionlimit(6000)
    slot = int(sys.argv[1])
    with context():
        (game.game.run if slot<4 else game.replay.run)(slot%4)
