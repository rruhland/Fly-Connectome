"""Replay a TT837 development streak with independent physics and CAD clearance."""
from pathlib import Path
from time import process_time
from unittest.mock import patch
import sys
from . import tt837_flight_envelope as E, tt775_witness as V
from .tt4_transfer_trial import _read,_write,_hash
from .tt19_view_full_game import digest_json

J,S,W = E.J,V.S,V.W


def run(panel,i):
    p = E.check()
    deck = p['decks'][panel]
    f = E.path(panel,i)
    z = _read(f)
    game = z['live']
    assert game and game['complete'] and z['score']>=100
    assert game['points'][-1]['reason']=='arm_fault'
    assert game['protocol']==z['protocol']==_hash(E.PLAN)
    assert game['start']==z['start'] and game['end']==z['end']
    assert S.match.verify_stream(game,deck,i)==z['score']
    files = [Path(m.__file__) for m in (E,J,V,W,S.match,S.C.NEAR.local.partner)]
    files += [Path(__file__),E.PLAN,f]
    mem = J.C.Memory('carry',p['starts'][panel])
    m = E.Motor()
    for k in range(i+1):
        src = E.path(panel,k)
        files.append(src)
        r = _read(src)
        assert mem.state()==r['start'] and r['protocol']==z['protocol']
        hist = r['live']
        if not hist:
            g = Path(_read(E.H.L.PLAN)['sources'][panel][k])
            assert _hash(g)==r['source']
            files.append(g)
            hist = _read(g)
        mem,trace = J.verify(hist,m,mem,bool(r['live']))
        assert mem.state()==r['end'] and trace==r['trace']
    assert z['trace'][0]['digest']==digest_json(z['start'])
    if i<11:
        target = E.path(panel,i+1)
        if target.exists():
            assert _read(target)['start']==z['end']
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
    assert n==z['score']
    report = dict(assigned=deck['assessment'][i]['id'],panel=panel,index=i,returns=n,
        historical=True,start=z['start']['n'],end=z['end']['n'],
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
