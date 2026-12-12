"""Training snapshot generation and audit for TT2102, including failed alerts."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
from . import tt2102_deep_drill as R, tt2101_vertical_audit as V
from .tt4_transfer_trial import _hash,_read,_write

ROOT = Path('artifacts/tt2103_drill_cuts')
H,D = R.H,R.H.D


def design(slot):
    d = ROOT/str(slot)
    d.mkdir(parents=True)
    p = R.ROOT/str(slot)/'prior'
    files = [Path(m.__file__) for m in (R,D,D.B,D.P,D.P.E,R.Q,H.Z.J.D)]
    files.extend([Path(__file__),p/'protocol.json',p/'fixed.json'])
    groups = []
    for i,h in enumerate(_read(p/'fixed.json')['files']):
        f = p/f'fixed-{i:02}.json.gz'
        files.append(f)
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            rows = list(D.B.point_rows(pt,i,'tt2102'))[1:]
            if rows:
                groups.append(dict(panel='tt2102',f=str(f),j=j,rows=rows))
    _write(d/'protocol.json',dict(pins=H.W.T.G.B.A.pins(files),groups=groups,offsets=[0],
        method='All TT2102 earned arrivals. Reissue physical onset, touch, legal credit and separation. '
        'Keep all alerts in order, including false alarms. Preserve an untrained fourth cohort.'))


@contextmanager
def study(slot):
    d = ROOT/str(slot)
    with patch.multiple(D,ROOT=d,PLAN=d/'protocol.json',DATA=d/'physical.npz',OFFSETS=[0],
                        PANELS=dict(D.PANELS,tt2102=R)):
        yield


def capture(slot):
    design(slot)
    with study(slot):
        D.run(int(slot))
        assert not _read(D.ROOT/'summary.json')['errors']


def alert(w):
    return (H.Z.J.D.Depth().estimate(w['ticks'][0]['x']) or 0.)>=1.1


def samples(m,slot):
    with study(slot):
        return [v for v in D.load(m,0) if alert(v[2])]


def report():
    paths = [Path(__file__),Path(V.__file__),Path(R.__file__)]
    panels = []
    ids = set()
    for i in range(4):
        d = ROOT/str(i)
        games,s,visits,files = V.collect('prior',R.study(i),R.ROOT/str(i))
        paths.extend(files+[d/'protocol.json',d/'summary.json',d/'physical.npz'])
        meta = _read(d/'summary.json')
        assert not meta['errors'] and _hash(d/'physical.npz')==meta['fixture']
        assert _hash(d/'protocol.json')==meta['protocol']
        pairs = [(w,r) for g in games for p in g['points'] for w,r in
                 zip(p['windows'][1:],V.A.A.G.offers(p),strict=True)]
        assert len(pairs)==len(visits)==s['answered']
        cues = []
        for (w,r),row,v in zip(pairs,meta['rows'],visits,strict=True):
            assert v['legal']==r['paid']==row['paid'] and row['prefix'] not in ids
            ids.add(row['prefix'])
            cues.append(dict(launch=v['launch'],leg=v['k'],alert=alert(w),deep=r['v']['depth']>=1.1,
                paid=r['paid'],prefix=row['prefix']))
        panels.append(dict(panel=R.PANELS[i],answered=s['answered'],returns=s['stats']['total'],
            commands=s['commands'],deep=sum(c['deep'] for c in cues),alerts=sum(c['alert'] for c in cues),
            saved=sum(c['alert'] and c['paid'] for c in cues),false=sum(c['alert'] and not c['deep'] for c in cues),
            missed=sum(c['deep'] and not c['alert'] for c in cues),rows=cues))
    return dict(pins=H.W.T.G.B.A.pins(paths),panels=panels,passed=sum(p['alerts'] for p in panels)>=24)


if __name__=='__main__':
    if sys.argv[1]=='report':
        s = report()
        _write(ROOT/'summary.json',s)
        for p in s['panels']:
            print({k:v for k,v in p.items() if k!='rows'})
    else:
        capture(sys.argv[1])
