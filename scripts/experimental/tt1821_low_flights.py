"""Practice inputs for the previously under-served lower flight group."""
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(4000)
from . import tt1820_rapid_failures as A, tt1780_depth_cuts as C
from .tt4_transfer_trial import _read,_write,_hash

D,Q,V = C.D,A.Q,A.V
P = D.P
ROOT = Path('artifacts/tt1821_low_flights')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'
TEST = [*C.L.E.SOURCES[1:],C]


def design():
    ROOT.mkdir()
    files = [Path(__file__),Path(A.__file__),Path(D.__file__),Path(V.__file__),
             A.ROOT/'summary.json',Q.PLAN,P.V.C.L.F.CPP]
    for src in TEST:
        files += [src.PLAN,src.DATA,src.ROOT/'summary.json']
    groups = []
    wanted = [r for r in _read(A.ROOT/'summary.json')['rows'] if r['flight'][1]<1.]
    train = {r['prefix'] for r in wanted if r['panel']<=1543}
    for panel,i,f in _read(Q.PLAN)['sources']:
        if panel>1543:
            continue
        for j,pt in enumerate(D.read(Path(f))['points']):
            rows = [dict(r,num=panel) for r in D.B.point_rows(pt,i,str(panel)) if r['prefix'] in train]
            if rows:
                groups.append(dict(panel='tt1366',f=f,j=j,rows=rows))
                files.append(Path(f))
    assert len(train)==sum(len(g['rows']) for g in groups)==18
    assert {r['launch'] for r in wanted if r['panel']<=1543}.isdisjoint(
        r['launch'] for r in wanted if r['panel']>1543)
    _write(PLAN,dict(pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files},
        offsets=[0],groups=groups,held=[r['prefix'] for r in wanted if r['panel']>1543],
        method='At onset TT1730 public projected height below one meter on an '
        'earned arrival. All nine rapid panels, first five practice, last four '
        'for subsequent comparison. Historical group after inspecting faults. '
        'Reuse verified TT1607, 1654, 1706, 1780 cuts on later 24.'))


def study():
    return patch.multiple(D,ROOT=ROOT,PLAN=PLAN,DATA=DATA,OFFSETS=[0])


def run(slot):
    with study():
        D.run(slot)
    assert not _read(ROOT/'summary.json')['errors']


def cases(m,held):
    if not held:
        with study():
            yield from D.load(m,0)
        return
    expected = _read(PLAN)['held']
    seen = []
    for source in TEST:
        for item in source.load(m,0):
            r,pt,w,c,l = item
            if V.flight(w['ticks'][0]['x'])[1]<1.:
                seen.append(r['prefix'])
                yield item
    assert seen==expected


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
