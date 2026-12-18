"""CL561. Changes in joint inverse memory across sensor and actuator changes."""
from copy import deepcopy
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import body_retest as drop, return_memory as prior
from .return_memory import worker, trial, inverse, digest

ROOT = Path('artifacts/cl561_pooled_return')
ROLES = ('rolling','before','one','pooled','cold')


def pool(before,after):
    merged = deepcopy(before)
    for p in after:
        np.testing.assert_array_equal(before.stride,p.stride)
        assert p.n>before.n
        merged.gram += p.gram-before.gram
        merged.target += p.target-before.target
        merged.n += p.n-before.n
    merged.reset()
    return merged


def recover(slot,files):
    path = drop.ROOT/f'online-{slot}.json.gz'
    files.add(path)
    record = worker._read(path)
    assert all(digest(k)==v for k,v in record['pins'].items())
    step = drop.transform(record['survey'],'online',drop.study.build,None,None)
    model = step.__self__.player.model
    before = deepcopy(model)
    bus = drop.job.Earlier(step)
    d = record['record']
    for i,((x,q,*_),u) in enumerate(zip(d['history'],d['tape']['actions'],strict=True)):
        reading = np.array(q) if not i or i%2 else np.full(5,np.nan)
        np.testing.assert_array_equal(bus.step(x,reading),u[:5])
    before.reset()
    model.reset()
    return before,model


class Bank(prior.Bank):
    def __init__(self,arm,files):
        self.arm = arm
        self.train = worker.training(files)
        files.update([Path(__file__),trial.engine.motor.BANK,drop.source.FIT,
                      inverse.fast.ensemble.job.forecast.optics.gap.DATA])
        files.update(Path(m.__file__) for m in (drop,drop.study,drop.job,drop.study.snapshot,
                                               drop.fit,drop.source,prior))
        self.ids = set()  # Familiar table experience, as specified in protocol.
        starts,ends = zip(*(recover(i,files) for i in range(4)))
        first = starts[0]
        for p in starts[1:]:
            assert p.n==first.n
            np.testing.assert_array_equal(p.gram,first.gram)
            np.testing.assert_array_equal(p.target,first.target)
        self.models = (first,ends[0],pool(first,ends),inverse.skill.Policy(first.stride))


if __name__=='__main__':
    with patch.multiple(trial,ROOT=ROOT,Bank=Bank):
        trial.run(int(sys.argv[1]))
