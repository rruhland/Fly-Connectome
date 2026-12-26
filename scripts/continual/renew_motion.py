"""CL1442. Active releases with refreshed pitch forecasts."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
from . import as_placed as original, lively_surface as lively, arm_profile as arm

ROOT = Path('artifacts/cl1442_renew_motion')
SCRIPT = 'renew_motion'
PANELS = dict(cl1434=lively.LEVEL,cl1420=original.LEVEL)
MODES = ('vision','frozen')
JOBS = [(p,m,g) for m in MODES for p in PANELS for g in range(4)]


class SimulationProfile(arm.Profile):
    """Different simulated launches can produce identical quantized histories.

    Count each launch in play but do not write the same movement twice.
    The offline importer retains its existing repeated-file rejection.
    """
    def follow(self,tape,learn=True):
        token = arm.fingerprint(tape)
        if learn and token in self.past:
            print('Repeated motion skipped',token,len(tape),flush=True)
            return []
        return super().follow(tape,learn)


@contextmanager
def condition(panel,mode):
    with (patch.object(arm,'Profile',SimulationProfile),
          patch.multiple(original,LEVEL=PANELS[panel],ROOT=ROOT/panel),original.condition(mode) as run):
        base = run.setup
        @contextmanager
        def setup(g):
            with base(g),patch.object(run.play,'SCRIPT',SCRIPT):
                yield
        with patch.object(run,'setup',setup):
            yield run


def generate(slot):
    p,m,g = JOBS[slot]
    with condition(p,m) as run:
        run.path(g).parent.mkdir(parents=True,exist_ok=True)
        with run.setup(g):
            run.play.generate(g)


if __name__=='__main__':
    generate(int(sys.argv[1]))
