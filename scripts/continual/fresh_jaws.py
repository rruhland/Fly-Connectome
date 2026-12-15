"""CL183. Native game catalog, simultaneous wrist captures and disjoint allocations."""
from contextlib import contextmanager
from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from . import camera_games as base, jaw_views as images
from .camera_games import deck,live,OFFSETS,digest,_read

ROOT = Path('artifacts/cl183_fresh_jaws')
PLAN = ROOT/'PROTOCOL.md'
RESERVE = ROOT.parent/'tt2417_cl183_roster'
TOOLS = (.09,-.09,.15,-.15)


def context():
    return patch.multiple(deck,ROOT=ROOT,PLAN=PLAN,RESERVE=RESERVE,DECK=RESERVE/'allocation.json',
                          SOURCE=ROOT/'sources.json.gz',SEED=31683000)


@contextmanager
def study():
    original = base.protocol
    def protocol(i,name):
        p = original(i,name)
        for f in (Path(__file__),Path(images.__file__),images.ROOT/'results.json',
                  ROOT.parent/'cl182_jaw_games/results.json'):
            p['pins'][str(f.resolve().relative_to(Path.cwd()))] = digest(f)
        p['gate'] = 'CL183 independent camera calibration catalog.'
        return p
    with patch.multiple(base,ROOT=ROOT,PLAN=PLAN,RESERVE=RESERVE,TOOLS=TOOLS,context=context,protocol=protocol):
        yield


class Cameras:
    def __init__(self,slot):
        self.slot = slot
        self.n = 0
        self.poses = images.roster(18300)

    def __iter__(self):
        k = images.schedule().index((self.slot,self.n))
        self.n += 1
        yield (0.,0.,0.,0.)
        yield from self.poses[:,k]


def verify():
    d = _read(RESERVE/'allocation.json')['deck']['fingerprints']
    for root in (base.RESERVE,base.prior.drop.table.RESERVE):
        prev = _read(root/'allocation.json')['deck']['fingerprints']
        assert set(d).isdisjoint(prev) and set(d.values()).isdisjoint(prev.values())


if __name__=='__main__':
    sys.setrecursionlimit(5000)
    if len(sys.argv)==1:
        with context():
            deck.design()
        verify()
    else:
        slot,role = int(sys.argv[1]),sys.argv[2]
        poses = Cameras(slot)
        verify()
        with study(),patch.object(base,'POSES',poses):
            base.run(slot,role)
        assert poses.n==4
