"""CL1459. Within-activation and between-activation response learning."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import renew_motion as base

ROOT = Path('artifacts/cl1459_midflight_memory')
MODES = ('table','generic')


class Generic(base.SimulationProfile):
    def __init__(self,saved=None):
        super().__init__(saved)
        if saved is None:
            self.model.w[:] = np.tile([0,.25,.5,.25,0,0,0,0],3)


@contextmanager
def setting(mode):
    assert mode in MODES
    profile = Generic if mode=='generic' else base.SimulationProfile
    original = base.condition
    @contextmanager
    def condition(panel,arm_mode):
        with original(panel,arm_mode) as run:
            setup = run.setup
            @contextmanager
            def configured(g):
                with setup(g):
                    episode = run.play.episode
                    @contextmanager
                    def trial(engine,*args):
                        def send(header,sample):
                            if header and not header.get('pause'):
                                header = dict(header,generic=mode=='generic')
                            return engine(header,sample)
                        with episode(send,*args) as result:
                            yield result
                    with patch.object(run.play,'episode',trial):
                        yield
            with patch.object(run,'setup',configured):
                yield run
    with patch.multiple(base,SCRIPT='midflight_memory',ROOT=ROOT/mode,
                        SimulationProfile=profile,condition=condition):
        yield


if __name__=='__main__':
    slot = int(sys.argv[1])
    with setting(MODES[slot//8]):
        base.generate(slot%8)
