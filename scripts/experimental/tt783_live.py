"""Rerun a complete cross-roster game with the actual earned clock and fresh camera reads."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt783_cross_roster as X
from .tt4_transfer_trial import _read,_write,_hash

P,G,T,S,C = X.P,X.G,X.T,X.S,X.C


def run(i):
    p = T.check()
    f = X.path('transfer',i)
    z = _read(f)
    assert z['complete'] and z['index']==i and z['protocol']==_hash(X.PLAN)
    prev = X.path('transfer',i-1) if i else X.SEED
    assert _read(prev)['end']==z['start']
    S.C.worker([1])
    S.M.WORLD[0][0].max_steps = 1000000
    m = G.L.D.Field()
    start = process_time()
    g = X.native(i,p['deck'],m,X.memory('transfer',z['start']))
    cpu = process_time()-start
    check,trace = C.verify(g,m,X.memory('transfer',z['start']),True)
    assert check.state()==g['end']==z['end'] and trace==z['trace']
    old = X.origin(z)
    assert g['returns']==old['returns']
    for a,b in zip(g['points'],old['points'],strict=True):
        for k in ('actions','events','placements','card','shot','reason','opening_count','closing_count'):
            assert a[k]==b[k],k
        for u,v in zip(a['windows'],b['windows'],strict=True):
            assert all(u[k]==v[k] for k in ('pre','ticks','t'))
    g.update(trace=trace,cpu=cpu,pins={str(b.resolve().relative_to(Path.cwd())):_hash(b)
             for b in (prev,Path(__file__),f,X.PLAN,Path(z['origin']))})
    _write(X.ROOT/f'live-{i:02}.json.gz',g)
    print(i,g['returns'],g['start']['n'],g['end']['n'],cpu)


if __name__=='__main__':
    with P.M.context(),P.C.context(),X.context(),patch.object(G,'Movement',C.Motion):
        run(int(sys.argv[1]))
