"""Replay a TT850 development streak with independent physics and CAD clearance."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt850_mixed_consensus as E, tt775_witness as V
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,S,W = E.J,V.S,V.W


def run(panel,i):
    p = E.check()
    deck = p['decks'][panel]
    f = E.path(panel,i,'trio')
    game = _read(f)
    assert game['complete'] and game['returns']>=100 and game['points'][-1]['reason']=='arm_fault'
    assert game['protocol']==_hash(E.PLAN) and S.match.verify_stream(game,deck,i)==game['returns']
    files = [Path(m.__file__) for m in (E,E.M,E.W,J,V,W,S.match,S.C.NEAR.local.partner)]
    files += [Path(__file__),E.PLAN,E.M.PLAN,E.W.PLAN,f,J.ROOT/'carry-23.json.gz']
    assert _read(files[-1])['end']==p['start']
    mem = J.C.Memory('carry',p['start'])
    m = E.M.Motor()
    for k in range(i+1):
        src = E.path(panel,k,'trio')
        files.append(src)
        r = _read(src)
        assert mem.state()==r['start'] and r['protocol']==game['protocol']
        assert r['panel']==panel and r['index']==k and r['role']=='trio'
        assert S.match.verify_stream(r,deck,k)==r['returns']
        mem,trace = J.verify(r,m,mem,True)
        assert mem.state()==r['end'] and trace==r['trace']
    assert game['trace'][0]['digest']==digest_json(game['start'])
    if i+1<E.N:
        target = E.path(panel,i+1,'trio')
        if target.exists():
            assert _read(target)['start']==game['end']
            files.append(target)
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
    report = dict(assigned=deck['assessment'][i]['id'],panel=panel,index=i,returns=n,
        historical=True,start=game['start']['n'],end=game['end']['n'],
        controls=sum(v['controls'] for v in proofs),
        samples=sum(v['clearance']['native_steps_and_final'] for v in proofs),
        replies=sum(v['stats']['answered'] for v in proofs),stretches=[v['stats']['near'] for v in proofs],
        nearest=min(v['clearance']['nearest']['signed_m'] for v in proofs),
        terminal=min(v['clearance']['terminal_state']['signed_m'] for v in proofs),cpu=process_time()-now)
    print(report,flush=True)
    _write(E.ROOT/f'witness-{panel}-{i:02}.json.gz',dict(report,points=proofs,
        pins={str(f.resolve().relative_to(Path.cwd())):_hash(f) for f in files}))


if __name__=='__main__':
    with J.context():
        run(int(sys.argv[1]),int(sys.argv[2]))
