from pathlib import Path
import pytest
from scripts.experimental import tt872_witness as V
from scripts.experimental.tt4_transfer_trial import _read,_hash


@pytest.mark.parametrize('index,card,score,state_n,lessons,controls,samples',[
    (10,6944,147,[159,4995],171,14213,113704),
    (16,9356,194,[165,5336],177,18659,149270),
])
def test_fresh_native_witness(index,card,score,state_n,lessons,controls,samples):
    E = V.E
    z = _read(E.ROOT/f'witness-{index:02}.json.gz')
    assert all(_hash(Path(f))==v for f,v in z['pins'].items())
    p = E.check()
    state = p['start']
    assert state==_read(E.D.LAST)['end']
    for i in range(index+1):
        g = _read(E.path('carry',i))
        assert not g['donor'] and g['start']==state and g['protocol']==_hash(E.PLAN)
        assert g['trace'][0]['digest']==V.digest_json(state)
        assert g['points'][-1]['reason']=='arm_fault'
        assert V.S.match.verify_stream(g,p['deck'],i)==g['returns']
        state = g['end']
    s = z
    assert s['returns']==g['returns']==score==s['replies']
    assert s['assigned']==p['deck']['assessment'][index]['id']==card and s['stretches']==[score]
    assert state['n']==state_n and len(state['lessons'])==lessons
    assert len(g['points'])==len(z['points'])==1
    proof = z['points'][0]
    q = g['points'][0]
    assert V.W.validate_record(proof,q,0)['closing']==score
    assert s['controls']==len(q['actions'])==controls
    for k in ('actions','events','placements'):
        assert proof[k+'_sha256']==V.digest_json(q[k])
    c = proof['clearance']
    assert c['clear'] and not c['penetration_samples']
    assert s['samples']==c['native_steps_and_final']==samples
    assert s['nearest']==c['nearest']['signed_m']>.0149
