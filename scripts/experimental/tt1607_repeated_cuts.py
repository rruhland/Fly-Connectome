"""Rebuild every TT1605 prior follow-up at onset and at public control six."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys
from . import tt1605_new_learning as F
from .tt4_transfer_trial import _hash,_read,_write
D = F.G.U.D
ROOT = Path('artifacts/tt1607_repeated_cuts')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'
SRC = F.ROOT/'prior'


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(D.__file__),Path(F.__file__),D.PLAN,SRC/'protocol.json',SRC/'fixed.json']
    groups = []
    for i,h in enumerate(_read(SRC/'fixed.json')['files']):
        f = SRC/f'fixed-{i:02}.json.gz'
        assert _hash(f)==h
        files.append(f)
        for j,pt in enumerate(D.read(f)['points']):
            rows = [r for r in D.B.point_rows(pt,i,'tt1605') if r['leg']]
            if rows:
                groups.append(dict(panel='tt1366',f=str(f),j=j,rows=rows))
    assert sum(len(g['rows']) for g in groups)==23
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        offsets=[0,6],groups=groups,method='Reproduce each original TT1605 follow-up '
        'at two times using the TT1430 referee. For later training and diagnosis only.'))


@contextmanager
def study():
    with patch.multiple(D,ROOT=ROOT,PLAN=PLAN,DATA=DATA,OFFSETS=[0,6]):
        yield


def run(slot):
    with study():
        D.run(slot)


def load(m,offset):
    with study():
        yield from D.load(m,offset)


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
