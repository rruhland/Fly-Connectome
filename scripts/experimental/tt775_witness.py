"""Independent reissue of a post-learning century with full CAD clearance checks."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys

from . import tt775_audit as A
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

C = A.C
T,P,S,W = C.T,C.P,C.S,C.R.W.W


def verify(i):
    deck = T.check()['deck']
    f = C.path('carry',i)
    z = _read(f)
    assert i>0 and z['returns']>=100 and min(z['start']['n'])>0
    earlier = C.path('carry',i-1)
    assert _read(earlier)['end']==z['start']
    src,game = C.resolve('carry',i)
    assert S.match.verify_stream(game,deck,i)==z['returns']
    a = A.audit('carry',C.G.L.D.Field(),deck,i+1)
    assert a['scores'][i]==z['returns']
    baseline = C.path('reset',i)
    ref,other = C.resolve('reset',i)
    delta = A.split(game,other)
    first = z['trace'][0]
    assert first['digest']==digest_json(z['start'])
    files = [Path(__file__),Path(A.__file__),Path(C.__file__),Path(W.__file__),C.PLAN,
             f,src,earlier,ref,baseline,*[C.path('carry',j) for j in range(i)]]
    for j in range(i):
        files.append(C.resolve('carry',j)[0])
    start = process_time()
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    proofs = []
    n = 0
    with (S.C.speed.fast_court(),W.court(ready) as (court,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',T.A.DRAW)):
        court.max_steps = 1000000
        for pt in game['points']:
            proof = W.replay_point(court,cad,pt,'carry')
            n = W.validate_record(proof,pt,n)['closing']
            for key in ('actions','events','placements'):
                assert proof[key+'_sha256']==digest_json(pt[key])
            assert proof['clearance']['clear'] and not proof['clearance']['penetration_samples']
            proofs.append(proof)
    assert n==z['returns']
    result = dict(assigned=deck['assessment'][i]['id'],index=i,returns=n,
        comparison=delta,start=z['start']['n'],end=z['end']['n'],
        controls=sum(v['controls'] for v in proofs),points=proofs,
        samples=sum(v['clearance']['native_steps_and_final'] for v in proofs),
        replies=sum(v['stats']['answered'] for v in proofs),cpu=process_time()-start,
        pins={str(p.resolve().relative_to(Path.cwd())):_hash(p) for p in files})
    print({k:v for k,v in result.items() if k not in ('points','pins')},flush=True)
    _write(C.ROOT/f'witness-{i:02}.json.gz',result)


if __name__=='__main__':
    with P.M.context(),P.C.context(),C.context():
        verify(int(sys.argv[1]))
