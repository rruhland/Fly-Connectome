"""CL1834. Extend a naturally rejected size by one delivered side exposure."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys

from . import flight_narrow as one
from .flight_narrow import base,trial,old,audit

ROOT = Path('artifacts/cl1834_size_blackout')
DATA = one.ROOT/'results.json.gz'


def roster():
    data = base.pair.read(DATA)
    out = []
    for r in data['rows']:
        fired = r['before']['rejected']
        if fired and fired[0]-r['start']['start']<5:
            assert fired[0]>r['start']['start']
            out.append((r['panel'],r['i']))
    return out


class Width:
    def __init__(self):
        self.seen = False
        self.skip = False

    def advance(self,oversized):
        ignore = self.skip
        self.skip = bool(oversized and not self.seen)
        self.seen |= bool(oversized)
        return ignore


def position(self,view,wrist,now,active):
    if not hasattr(self,'width'):
        self.width = Width()
    b = view['ball']
    large = b is not None and self.lock is not None and b[2]>=1.45*self.lock[2]
    if self.width.advance(active and large):
        self.previous = self.anchor = None
        self.gaps = 0
        return
    return one.position(self,view,wrist,now,active)


@contextmanager
def config(panel,i):
    root = ROOT/panel/str(i//24)
    with (one.config(panel,i),patch.object(trial,'ROOT',root),patch.object(old,'ROOT',root)):
        yield


def inputs():
    return [Path(__file__),ROOT/'PROTOCOL.md',DATA,*one.inputs()]


if __name__=='__main__':
    pins = old.src.pins(inputs())
    for panel,i in roster()[slice(*map(int,sys.argv[1:]))]:
        with config(panel,i),patch.object(audit.measured_gap.Gap,'position',position):
            j = one.key(panel,i)
            trial.ROOT.mkdir(parents=True,exist_ok=True)
            if not (trial.ROOT/f'cost-active-{j}.json').exists():
                trial.generate(j,'active',pins)
