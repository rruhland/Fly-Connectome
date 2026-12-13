"""Reconstruct direct motor learning from the practice outcomes only."""
from pathlib import Path
import sys
if __name__=='__main__':
    sys.setrecursionlimit(5000)

import numpy as np
from . import tt2270_low_transfer as T
from .tt4_transfer_trial import _read,_write,_hash

F,L,B = T.F,T.L,T.B
SUMMARY = T.ROOT/'summary.json'


def check(role):
    f = T.ROOT/f'{role}.npz'
    assert _read(f.with_suffix('.json'))==dict(plan=_hash(T.PLAN),data=_hash(f))
    with np.load(f) as packet:
        d = dict(packet)
    assert np.all(d['height']<=T.LIMIT)
    n = int(sum(d['groups']==0))
    base = np.broadcast_to(L.get_base()[1],d['moves'].shape) if role=='restart' else L.infer(
        d['x'],F.Q.S.models()[0])
    records = iter(d['records'])
    history = T.fit(role,d['x'][:n],base[:n],lambda z:next(records))
    np.testing.assert_array_equal(history['choices'],d['choices'])
    np.testing.assert_allclose(history['offsets'],d['offsets'],atol=1.e-12)
    z = history['offsets'][-1]
    shift = L.infer(d['x'],L.fit(d['x'][:n],z)) if role=='local' else z[0]
    np.testing.assert_allclose(base+shift,d['moves'],atol=1.e-12)
    return d


def report():
    files = [Path(__file__),T.PLAN,F.Q.DATA,F.Q.S.DATA,L.DATA,B.RESULT]
    stats = {}
    rows,x,y,n = L.G.load()
    with np.load(B.RESULT) as f:
        live = f['legal'].astype(bool)
    with np.load(F.Q.DATA) as f,np.load(F.Q.S.DATA) as h:
        prior = np.r_[F.Q.S.models()[0]['final'][:,0,0],f['records'][0,:,0,0,0],h['legal'][:,3]]
    assert n==204 and len(prior)==len(rows)==346
    for role in T.ROLES:
        d = check(role)
        files.extend(T.ROOT/f'{role}.{ext}' for ext in ('json','npz'))
        wins = d['result'][:,0,:].astype(bool)
        if role=='carry':
            first = d
        for k in ('height','prefix','x','groups','ids'):
            np.testing.assert_array_equal(d[k],first[k])
        np.testing.assert_array_equal(wins[:,:2],first['result'][:,0,:2])
        stats[role] = table = dict(curve=d['records'][:,:,0,0].sum(1).astype(int).tolist(),
                                  choices=d['choices'].tolist())
        for j,name in enumerate(('training','later','challenge')):
            ix = d['groups']==j
            ids = d['ids'][ix]
            before,initial,after = wins[ix].T
            if j==2:
                ref = live[ids,0]
                np.testing.assert_array_equal(before,live[ids,64])
                np.testing.assert_array_equal(initial,live[ids,L.START])
            else:
                ix0 = ids+j*n
                ref = y[ix0,0]
                np.testing.assert_array_equal(before,prior[ix0])
                np.testing.assert_array_equal(initial,y[ix0,L.START])
                np.testing.assert_allclose(d['x'][ix],x[ix0])
            table[name] = dict(n=len(ids),recorded=int(ref.sum()),before=int(before.sum()),
                initial=int(initial.sum()),after=int(after.sum()),saved=int((after&~before).sum()),
                lost=int((before&~after).sum()),paid=ids[after].tolist())
    c = stats['carry']
    a,b = c['later'],c['challenge']
    credit = {k:a['after']>v['later']['after'] and b['after']>=v['challenge']['after']
              for k,v in stats.items() if k!='carry'}
    return dict(pins=T.W.T.G.B.A.pins(files),stats=stats,credit=credit,
        passed=a['after']>=a['before']+3 and a['after']>a['recorded'] and b['after']>b['before'])


if __name__=='__main__':
    s = report()
    _write(SUMMARY,s)
    for role,v in s['stats'].items():
        print(role,v['curve'],[v[k]['after'] for k in ('training','later','challenge')])
    print(s['passed'],s['credit'])
