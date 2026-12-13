"""Reconstruct the two rapid development panels at the onset of earned shots."""
from pathlib import Path
import sys
from unittest.mock import patch
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2302_alignment_audit as H, tt2291_relative_audit as U
from .tt4_transfer_trial import _read,_write,_hash

ROOT = Path('artifacts/tt2303_rapid_cuts')
PLAN = ROOT/'protocol.json'
DATA = ROOT/'physical.npz'
D,Z = H.P.D,H.P.B.Z
PANELS = {'tt2280':U.study.A.ROOT,'tt2290':U.ROOT}
SOURCES = [PANELS['tt2280']/'online',PANELS['tt2290']/'relative/online']


def design():
    ROOT.mkdir(exist_ok=True)
    assert not DATA.exists()
    files = [Path(m.__file__) for m in (D,Z,D.B,U,U.study.A,H,H.T)]+[Path(__file__),H.ROOT/'summary.json']
    groups = []
    for (name,folder),src in zip(PANELS.items(),SOURCES,strict=True):
        files.extend([folder/'summary.json',src/'protocol.json',src/'fixed.json'])
        for i,h in enumerate(_read(src/'fixed.json')['files']):
            f = src/f'fixed-{i:02}.json.gz'
            assert _hash(f)==h
            files.append(f)
            for j,pt in enumerate(D.read(f)['points']):
                rows = [dict(r,program=pt['credit'][r['leg']]['eligibility']['program'])
                        for r in D.B.point_rows(pt,i,name) if r['leg']]
                if rows:
                    groups.append(dict(panel=name,f=str(f),j=j,rows=rows))
    _write(PLAN,dict(pins=H.P.W.T.G.B.A.pins(files),groups=groups,offsets=[0],
        method='All 36 TT2280 and TT2290 online deliveries. Replay actual native controls '
        'to public onset and check contact and legal outcomes. Preserve panel identities. '
        'The 20 low cases are for transfer evaluation of practice on earlier TT2260. '
        'Outcomes under the original policies are known. No fresh or streak credit.'))


def study():
    return patch.multiple(D,ROOT=ROOT,PLAN=PLAN,DATA=DATA,OFFSETS=[0],
                          PANELS=dict(D.PANELS,**{name:Z for name in PANELS}))


def capture(slot):
    design()
    with study():
        D.run(int(slot))
    verify()


def verify():
    meta = _read(ROOT/'summary.json')
    assert not meta['errors'] and meta['protocol']==_hash(PLAN) and meta['fixture']==_hash(DATA)
    assert all(_hash(Path(f))==v for f,v in _read(PLAN)['pins'].items())
    ids = set()
    for name,folder in PANELS.items():
        expected = _read(folder/'summary.json')['panels']['online']['rows']
        rows = [r for r in meta['rows'] if r['panel']==name]
        assert len(rows)==len(expected)==18
        for r,e in zip(rows,expected,strict=True):
            assert (r['launch'],r['leg'],r['paid'],r['program'])==(e['launch'],e['leg'],e['paid'],e['action'])
            ids.add(r['prefix'])
    assert len(ids)==36


if __name__=='__main__':
    capture(sys.argv[1])
