"""CL546. Controlled changes in table behavior after one active drop."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import recent_table as drop, feedback_forks as trial
from .feedback_forks import worker, digest, inverse

ROOT = Path('artifacts/cl546_return_memory')
ROLES = ('rolling','before','after_a','after_b','cold')


def recover(slot,files):
    path = drop.ROOT/f'recent-{slot}.json.gz'
    files.add(path)
    data = worker._read(path)
    assert all(digest(k)==v for k,v in data['pins'].items())
    command = drop.transform('recent',drop.study.build,None,None)
    player = command.__self__.player
    early = drop.job.Earlier(command)
    d = data['record']
    for i,((x,q,*_),u) in enumerate(zip(d['history'],d['tape']['actions'],strict=True)):
        reading = np.array(q) if not i or i%2 else np.full(5,np.nan)
        np.testing.assert_array_equal(early.step(x,reading),u[:5])
    model = player.model
    model.reset()
    return model


class Bank:
    def __init__(self,arm,files):
        self.arm = arm
        self.train = worker.training(files)
        files.update([Path(__file__),drop.MODEL,drop.ROOT/'fit.json',trial.engine.motor.BANK,
                      inverse.fast.ensemble.job.forecast.optics.gap.DATA])
        files.update(Path(m.__file__) for m in (drop,drop.study,drop.job,drop.reflex,drop.split))
        self.ids = set()  # No CL413 demonstration set here. CL545 training saw these starts.
        before = drop.transform('recent',drop.study.build,None,None).__self__.player.model
        self.models = (before,recover(0,files),recover(5,files),inverse.skill.Policy(before.stride))

    def policies(self,key,h,tape):
        def make(model):
            p = inverse.Player(self.arm,'frozen',model)
            p.cue(h,int(key[-1]))
            return lambda j,q,r:p.command(None,q,r)
        return [lambda j,q,r:tape[j],*map(make,self.models)]


@contextmanager
def context():
    with patch.multiple(trial,ROOT=ROOT,Bank=Bank):
        yield


if __name__=='__main__':
    with context():
        trial.run(int(sys.argv[1]))
