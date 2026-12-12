"""Re-execute an entire carried game with new live observations and no trajectory reuse."""
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch
from . import tt775_online_clock as C
from .tt4_transfer_trial import _read,_write,_hash

P,T,G,S = C.P,C.T,C.G,C.S


def run(i):
    deck = T.check()['deck']
    source,prev = C.path('carry',i),C.path('carry',i-1)
    z = _read(source)
    assert z['start']==_read(prev)['end'] and z['complete']
    model = G.L.D.Field()
    mem = C.Memory('carry',z['start'])
    S.C.worker([2])
    S.M.WORLD[0][0].max_steps = 1000000
    start = process_time()
    g = dict(index=i,returns=0,complete=False,points=[],role='carry',start=mem.state(),
             protocol=_hash(C.PLAN),donor=None)
    while not g['complete']:
        j = len(g['points'])
        card,shot = S.match.serve(deck,i,j)
        pt = T.point(card,shot,j,g['returns'],model,mem)
        assert pt['reason']!='timeout'
        g['points'].append(pt)
        g.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'])
        S.match.verify_stream(g,deck,i)
        print(i,j,g['returns'],pt['reason'],flush=True)
    g.update(cpu=process_time()-start,end=mem.state())
    restored,trace = C.verify(g,model,C.Memory('carry',g['start']),True)
    assert trace==z['trace'] and restored.state()==g['end']==z['end'] and g['returns']==z['returns']
    src,donor = C.resolve('carry',i)
    for pt,old in zip(g['points'],donor['points'],strict=True):
        for key in ('events','actions','placements','shot','card','reason','closing_count'):
            assert pt[key]==old[key],key
        for a,b in zip(pt['windows'],old['windows'],strict=True):
            for key in ('t','pre','ticks'):
                assert a[key]==b[key],key
    g.update(trace=trace,pins={str(p.resolve().relative_to(Path.cwd())):_hash(p)
             for p in (Path(__file__),source,prev,src,C.PLAN)})
    _write(C.ROOT/f'live-{i:02}.json.gz',g)
    print('exact',i,g['returns'],g['cpu'])


if __name__=='__main__':
    with P.M.context(),P.C.context(),C.context(),patch.object(G,'Movement',C.Motion):
        run(int(sys.argv[1]))
