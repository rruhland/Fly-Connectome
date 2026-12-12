"""Retain the 24 earned follow-ups from TT1745 for independent teacher practice."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__ == '__main__':
    sys.setrecursionlimit(4000)
from . import tt1745_live_impulses as L
from .tt4_transfer_trial import _hash, _read, _write

Z = L.R.Z
D = Z.D
ROOT = Path('artifacts/tt1780_depth_cuts')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'


def design():
    ROOT.mkdir()
    src = L.ROOT/'prior'
    files = [Path(__file__), Path(L.__file__), Path(Z.__file__), Path(D.__file__),
             src/'protocol.json', src/'prior.json']
    groups = []
    for i, h in enumerate(_read(src/'prior.json')['files']):
        f = src/f'prior-{i:02}.json.gz'
        assert _hash(f) == h
        files.append(f)
        for j, pt in enumerate(D.read(f)['points']):
            rows = [r for r in D.B.point_rows(pt, i, 'tt1745') if r['leg']]
            if rows:
                groups.append(dict(panel='tt1366', f=str(f), j=j, rows=rows))
    assert sum(len(g['rows']) for g in groups) == 24
    _write(PLAN, dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        offsets=[0,6], groups=groups, method='Retain all TT1745 ordinary follow-ups for '
        'diagnostic reissue, including the four deep misses. Match physical awards, '
        'contacts and departure speeds at onset and six controls later.'))


def study():
    return patch.multiple(Z,ROOT=ROOT,PLAN=PLAN,DATA=DATA)


def capture(slot):
    with study():
        Z.capture(slot)
    assert not _read(ROOT/'summary.json')['errors']


def load(m,offset):
    with study():
        yield from Z.load(m,offset)


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
