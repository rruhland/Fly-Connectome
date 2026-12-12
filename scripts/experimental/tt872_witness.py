"""Independently replay a primary TT872 streak and verify carried choices."""
from pathlib import Path
from time import process_time,sleep
from unittest.mock import patch
import sys
from . import tt872_fresh_competence as E, tt775_witness as V
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,S,W = E.J,V.S,V.W


def run(i):
    p = E.check()
    deck = p['deck']
    files = [Path(m.__file__) for m in (E,E.U,E.M,E.X.M,E.W,J,V,W,S.match,S.C.NEAR.local.partner)]
    files += [Path(__file__),E.PLAN,E.D.LAST]
    assert _read(E.D.LAST)['end']==p['start']
    mem = E.memory('carry',p['start'])
    m = E.motor('carry')
    for k in range(i+1):
        src = E.path('carry',k)
        files.append(src)
        r = _read(src)
        assert r['complete'] and not r['donor'] and r['points'][-1]['reason']=='arm_fault'
        assert mem.state()==r['start'] and r['protocol']==_hash(E.PLAN)
        assert r['index']==k and r['role']=='carry'
        assert S.match.verify_stream(r,deck,k)==r['returns']
        mem,trace = E.verify(r,m,mem,True)
        assert mem.state()==r['end'] and trace==r['trace']
    game = r
    assert game['returns']>=100
    assert game['trace'][0]['digest']==digest_json(game['start'])
    ready = _read(S.C.NEAR.source.PLAN)['ready']
    now = process_time()
    proofs = []
    n = 0
    with (S.C.speed.fast_court(),W.court(ready) as (court,cad),S.C.NEAR.local.partner.enabled([]),
          patch.object(S.M.C.core,'draw',J.T.A.DRAW)):
        court.max_steps = 1000000
        for pt in game['points']:
            proof = W.replay_point(court,cad,pt,'carry')
            n = W.validate_record(proof,pt,n)['closing']
            for key in ('actions','events','placements'):
                assert proof[key+'_sha256']==digest_json(pt[key])
            assert proof['clearance']['clear'] and not proof['clearance']['penetration_samples']
            proofs.append(proof)
    assert n==game['returns']
    report = dict(assigned=deck['assessment'][i]['id'],index=i,returns=n,
        start=game['start']['n'],end=game['end']['n'],
        competence=[len(game[k]['lessons']) for k in ('start','end')],
        controls=sum(v['controls'] for v in proofs),
        samples=sum(v['clearance']['native_steps_and_final'] for v in proofs),
        replies=sum(v['stats']['answered'] for v in proofs),stretches=[v['stats']['near'] for v in proofs],
        nearest=min(v['clearance']['nearest']['signed_m'] for v in proofs),
        terminal=min(v['clearance']['terminal_state']['signed_m'] for v in proofs),cpu=process_time()-now)
    print(report,flush=True)
    _write(E.ROOT/f'witness-{i:02}.json.gz',dict(report,points=proofs,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    if sys.argv[1]=='follow':
        for j in range(E.N):
            f = E.path('carry',j)
            while not f.exists():
                sleep(4)
            if _read(f)['returns']>=100:
                break
        else:
            sys.exit(0)
    else:
        j = int(sys.argv[1])
    print('checking',j,flush=True)
    with E.context('carry'):
        run(j)
