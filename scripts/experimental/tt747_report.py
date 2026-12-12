"""Audit the rolling movement using only the logged public inputs and check native results."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import sys
import numpy as np
from . import tt747_rolling_games as G, tt731_report as Q
from .tt4_transfer_trial import _read,_write,_hash

M,T,C = G.M,G.T,G.C


def verify(game,p):
    counts = Counter()
    for pt in game['points']:
        for w,c in zip(pt['windows'],pt['credit'],strict=True):
            assert w['t']==c['onset'] and c['eligibility']==dict(action=1)
            assert len(w['pre'])==14 and len(w['ticks'])>=11
            prev = w['pre'][-1]['q']
            d = None
            for j,o in enumerate(w['ticks']):
                if j<=10:
                    if o['x'] is not None and o['x'][4]<-.85:
                        d = p.read(j,o['x'])[0]
                        counts['updates'] += 1
                    else:
                        counts['missing'] += 1
                b = M.F.B.body(o['q'],prev,o['ref'])
                t = w['t']+j
                assert t<=c['t']
                u = np.r_[np.clip(d[j]-p.gain@b,-.8,.8),0.] if j<20 else np.zeros(6)
                assert pt['actions'][t]==u.tolist()
                prev = o['q']
                counts['commands'] += 1
            counts['receipts'] += 1
    return counts


def report():
    p = T.check()
    model = G.model()
    r = Q.audit.study('rolling',p)
    old = _read(C.ROOT/'summary.json')['results']
    pairs = {k:Q.audit.compare(r,old[k]) for k in ['stock','drive']}
    assert all(v['matched_first']==24 for v in pairs.values())
    games = [_read(T.path('rolling',i)) for i in range(24)]
    checks = sum((verify(g,model) for g in games),Counter())
    assert checks['receipts']==r['total']+24
    r['geometry'] = Q.G.study(games)
    advance = r['median']>8 and r['total']>221 and r['zeros']<4
    print({k:r[k] for k in ['median','total','best','scores','zeros','answers','cpu','receive_x_z_speed']})
    print(pairs,checks,advance)
    _write(G.ROOT/'summary.json',dict(protocol=_hash(G.PLAN),audit=_hash(Path(__file__)),
           result=r,pairs=pairs,checks=checks,advance=advance))


def witness():
    s = _read(G.ROOT/'summary.json')
    assert s['protocol']==_hash(G.PLAN)
    i = int(np.argmax(s['result']['scores']))
    f = T.path('rolling',i)
    assert _hash(f)==s['result']['files'][i]
    # TT613 names its input carry. The policy here is fixed.
    with patch.object(T,'path',return_value=f):
        Q.W.verify(i)


if __name__=='__main__':
    with M.context(),C.context(),G.context():
        {'report':report,'witness':witness}[sys.argv[1]]()
