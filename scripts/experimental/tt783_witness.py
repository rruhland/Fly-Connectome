"""Separately check the signed simulation, then bind its trajectory to chronological carry."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt783_audit as A
from .tt19_view_full_game import digest_json
from .tt4_transfer_trial import _read,_write,_hash

X,P,T,S = A.X,A.P,A.T,A.S
W = X.C.R.W.W


def witness(z):
    src = Path(z['origin'])
    g = X.origin(z)
    i = z['index']
    assert g['complete'] and g['returns']>=100
    assert S.match.verify_stream(g,T.check()['deck'],i)==z['returns']
    f = X.ROOT/f'reissue-{i:02}.json.gz'
    if f.exists():
        old = _read(f)
        if old['source']==_hash(src):
            return f
        f = X.ROOT/f'reissue-{i:02}-{_hash(src)[:12]}.json.gz'
        if f.exists():
            assert _read(f)['source']==_hash(src)
            return f
    start = process_time()
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    paid,proofs = 0,[]
    with (S.C.speed.fast_court(),W.court(ready) as (court,cad),
          S.C.NEAR.local.partner.enabled([]),patch.object(S.M.C.core,'draw',T.A.DRAW)):
        court.max_steps = 1000000
        for pt in g['points']:
            v = W.replay_point(court,cad,pt,'transfer')
            paid = W.validate_record(v,pt,paid)['closing']
            for k in ('actions','events','placements'):
                assert v[k+'_sha256']==digest_json(pt[k])
            assert v['clearance']['clear'] and not v['clearance']['penetration_samples']
            proofs.append(v)
    assert paid==g['returns']
    pins = [Path(__file__),Path(W.__file__),src,X.PLAN]
    info = dict(index=i,source=_hash(src),returns=paid,controls=sum(v['controls'] for v in proofs),
                samples=sum(v['clearance']['native_steps_and_final'] for v in proofs),
                replies=sum(v['stats']['answered'] for v in proofs),cpu=process_time()-start)
    print(info,flush=True)
    _write(f,dict(info,points=proofs,pins={str(q.resolve().relative_to(Path.cwd())):_hash(q) for q in pins}))
    return f


def confirm(i):
    out = X.ROOT/'summary.json'
    summary = _read(out)
    assert summary['protocol']==_hash(X.PLAN)
    assert summary['audit']==_hash(Path(A.__file__))
    m = X.C.G.L.D.Field()
    deck = T.check()
    results,games = A.audit('transfer',24,m,deck)
    assert results==summary['results']['transfer']
    z = games[i]
    assert z['returns']==results['best']
    f = witness(z)
    proof = _read(f)
    assert proof['source']==z['source'] and proof['returns']==z['returns']
    assert all(_hash(Path(k))==h for k,h in proof['pins'].items())
    files = [f,out,X.SEED,X.PLAN,Path(__file__),Path(A.__file__),*[X.path('transfer',k) for k in range(24)]]
    files += [Path(g['origin']) for g in games]
    result = dict(index=i,assigned=deck['deck']['assessment'][i]['id'],returns=z['returns'],
                  start=z['start']['n'],end=z['end']['n'],witness=f.name,
                  controls=proof['controls'],samples=proof['samples'],replies=proof['replies'])
    print(result)
    _write(X.ROOT/'verified.json',dict(result,pins={str(q.resolve().relative_to(Path.cwd())):_hash(q) for q in files}))


if __name__=='__main__':
    with P.M.context(),P.C.context(),X.context(),patch.object(X.C.G,'Movement',X.C.Motion):
        mode,i = sys.argv[1],int(sys.argv[2])
        if mode=='check':
            witness(_read(X.path('pilot-transfer',i)))
        elif mode=='confirm':
            confirm(i)
        else:
            raise ValueError(mode)
