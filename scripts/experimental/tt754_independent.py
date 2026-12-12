"""Run online start 20 independently while the frozen start is being extended."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt754_long_point as L
from .tt4_transfer_trial import _read,_write,_hash

P,T = L.P,L.P.T


def independent(role):
    assert role in ('carry','reset') and _read(P.ROOT/'pilot.json')['extend']
    with P.M.context(),P.C.context(),P.context():
        plan = T.check()
        f = T.path(role,20)
        prev = _read(T.path(role,19))
        assert prev['protocol']==_hash(P.PLAN) and prev['complete']
        assert not f.exists()
        mem = P.Memory(role,prev['end'] if role=='carry' else None)
        L.S.C.worker([P.ROLES.index(role)])
        arena = L.S.M.WORLD[0][0]
        assert arena.max_steps==24000
        arena.max_steps = L.LIMIT
        model = P.Motor()
        start = process_time()
        z = dict(role=role,protocol=_hash(P.PLAN),index=20,points=[],returns=0,complete=False,
                 start=mem.state(),source=None,reused=0,independent=_hash(Path(__file__)))
        while not z['complete']:
            j = len(z['points'])
            card,shot = L.S.match.serve(plan['deck'],20,j)
            pt = T.point(card,shot,j,z['returns'],model,mem)
            assert pt['reason']!='timeout'
            z['points'].append(pt)
            z.update(complete=pt['reason']=='arm_fault',returns=pt['closing_count'],end=mem.state())
            L.S.match.verify_stream(z,plan['deck'],20)
        z['cpu'] = process_time()-start
        _write(f,z)
        print(role,20,z['returns'],z['cpu'],flush=True)
        with patch.object(L.S.C,'worker',lambda _:None):
            P.run(role,True)


if __name__=='__main__':
    independent(sys.argv[1])
