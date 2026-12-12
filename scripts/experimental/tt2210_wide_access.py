"""Measure prepositioning, face access and actual successes on deep approaches."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)
import numpy as np
from . import tt2194_rim_audit as A, tt2190_speed_envelope as S, tt2105_individual_drill as P
from .tt4_transfer_trial import _hash,_read,_write

T,C,W = A.T,P.B.C,P.W
ROOT = Path('artifacts/tt2210_wide_access')


@contextmanager
def study():
    with patch.object(C,'ROOT',ROOT):
        yield


def capture():
    # TT2103 organizes drills by slot but TT2193 has just one prior deck.
    folder = ROOT/'0'
    folder.mkdir(parents=True)
    p = T.ROOT/'prior'
    files = [Path(m.__file__) for m in (C,C.D,C.D.B,C.D.P,C.D.P.E,C.R,T,A)]
    files.extend([Path(__file__),p/'protocol.json',p/'fixed.json',A.ROOT/'summary.json'])
    groups = []
    for i,h in enumerate(_read(p/'fixed.json')['files']):
        f = p/f'fixed-{i:02}.json.gz'
        files.append(f)
        assert _hash(f)==h
        for j,pt in enumerate(_read(f)['points']):
            rows = list(C.D.B.point_rows(pt,i,'tt2102'))[1:]
            if rows:
                groups.append(dict(panel='tt2102',f=str(f),j=j,rows=rows))
    assert len(groups)==12
    _write(folder/'protocol.json',dict(pins=W.T.G.B.A.pins(files),groups=groups,offsets=[0],
        method='Reissue the 12 TT2193 ordinary deep replies, preserving one per start. '
        'Keep separate from earlier 31 practice shots and older 18 held shots. '
        'Historical inspection only.'))
    with study(),C.study(0):
        C.D.run(0)
        assert not _read(C.D.ROOT/'summary.json')['errors']


def samples(m):
    with study():
        data = C.samples(m,0)
    assert len(data)==12
    return data


def report():
    d = ROOT/'0'
    files = [Path(__file__),d/'protocol.json',d/'summary.json',d/'physical.npz',S.PLAN,S.MOTOR,
             S.FLIGHT,S.DATA,S.ROOT/'summary.json',T.I.P.ROOT/'summary.json',P.DATA,A.ROOT/'summary.json']
    with np.load(S.MOTOR) as f,np.load(S.FLIGHT) as g,np.load(S.DATA) as h,np.load(P.DATA) as t:
        q = f['trace'][:,0,6:11]
        y = g['labels']
        keys = h['keys'].tolist()
        seeds = h['seeds'][:,1]
        cnt = h['counts']
        hist = _read(T.I.P.ROOT/'summary.json')['rows']
        assert [r['prefix'] for r in hist]==t['prefixes'].tolist()
    out = {}
    for group,b in [('wide',abs(y[:,0])>.2),('central',abs(y[:,0])<=.2)]:
        def achieved(k):
            return [sum(r[k]['paid'] and r[k]['stable']>=n for i,r in enumerate(hist) if b[i])
                    for n in [0,12]]
        out[group] = dict(n=int(b.sum()),onset=achieved('early'),delayed=achieved('late'),
            nominal=np.nanmedian(seeds[b,7:9],axis=0).tolist(),
            travel=np.nanmedian(abs(q[b]-seeds[b,:5]),axis=0).tolist(),
            access={k:int((cnt[b,i]>0).sum()) for i,k in enumerate(keys) if k.startswith('65_')})
    return dict(pins=W.T.G.B.A.pins(files),correlation=float(np.corrcoef(y[:,0],q[:,0])[0,1]),groups=out)


if __name__=='__main__':
    capture()
    s = report()
    _write(ROOT/'summary.json',s)
    print(s['correlation'],s['groups'])
