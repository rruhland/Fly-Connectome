from pathlib import Path
from scripts.experimental import tt872_witness as V
from scripts.experimental.tt4_transfer_trial import _read,_hash


def test_fresh_native_witness():
    E = V.E
    z = _read(E.ROOT/'witness-10.json.gz')
    assert all(_hash(Path(f))==v for f,v in z['pins'].items())
    p = E.check()
    state = p['start']
    assert state==_read(E.D.LAST)['end']
    for i in range(11):
        g = _read(E.path('carry',i))
        assert not g['donor'] and g['start']==state and g['protocol']==_hash(E.PLAN)
        assert g['trace'][0]['digest']==V.digest_json(state)
        assert g['points'][-1]['reason']=='arm_fault'
        assert V.S.match.verify_stream(g,p['deck'],i)==g['returns']
        state = g['end']
    s = z
    assert s['returns']==g['returns']==147==s['replies']
    assert s['assigned']==p['deck']['assessment'][10]['id']==6944 and s['stretches']==[147]
    assert state['n']==[159,4995] and len(state['lessons'])==171
    assert len(g['points'])==len(z['points'])==1
    proof = z['points'][0]
    q = g['points'][0]
    assert V.W.validate_record(proof,q,0)['closing']==147
    assert s['controls']==len(q['actions'])==14213
    for k in ('actions','events','placements'):
        assert proof[k+'_sha256']==V.digest_json(q[k])
    c = proof['clearance']
    assert c['clear'] and not c['penetration_samples']
    assert s['samples']==c['native_steps_and_final']==113704
    assert s['nearest']==c['nearest']['signed_m']>.0149
