from pathlib import Path

from scripts.experimental import tt783_cross_roster as X
from scripts.experimental.tt4_transfer_trial import _read,_hash
from scripts.experimental.tt19_view_full_game import digest_json


def test_sequential_transfer_and_first_difference():
    r = _read(X.ROOT/'summary.json')
    assert r['protocol']==_hash(X.PLAN)
    state = _read(X.SEED)['end']
    scores = []
    for i,h in enumerate(r['results']['transfer']['files']):
        f = X.path('transfer',i)
        assert h==_hash(f)
        z = _read(f)
        assert z['start']==state and z['complete']
        assert z['trace'][0]['digest']==digest_json(state)
        state = z['end']
        scores.append(z['returns'])
    assert scores==r['results']['transfer']['scores'] and state['n']==[48,1628]
    changes = r['comparisons']['scratch']['changes']
    assert len(changes)==1 and changes[0]['paid']==[True,False]
    assert changes[0]['returns']==[20,19]


def test_live_257_and_reissued_native_commands():
    r = _read(X.ROOT/'verified.json')
    z = _read(X.path('transfer',r['index']))
    proof = _read(X.ROOT/r['witness'])
    live = _read(X.ROOT/'live-20.json.gz')
    for obj in (r,proof,live):
        assert all(_hash(Path(k))==v for k,v in obj['pins'].items())
        assert obj['returns']==257
    assert proof['source']==z['source'] and proof['replies']==257
    assert all(live[k]==z[k] for k in ('start','end','trace'))
    assert len(proof['points'])==len(live['points'])==1
    p = proof['points'][0]
    for k in ('actions','placements','events'):
        assert digest_json(live['points'][0][k])==p[k+'_sha256']
    assert p['controls']==24671 and p['clearance']['native_steps_and_final']==197369
    assert p['clearance']['clear'] and p['clearance']['penetration_samples']==0
    assert p['clearance']['nearest']['signed_m']>.0149
