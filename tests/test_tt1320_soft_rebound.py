from unittest.mock import patch
from scripts.experimental import tt1321_rebound_only as R
from scripts.experimental.tt4_transfer_trial import _hash, _read

S,C = R.S,R.C


def test_alignment_and_measured_effect():
    seen = set(_read(C.PLAN)['seeds'])
    for module in (S,R):
        p = _read(module.PLAN)
        assert not seen.intersection(p['seeds'])
        seen.update(p['seeds'])
        result = _read(module.ROOT/'summary.json')
        with patch.multiple(C,ROOT=module.ROOT,PLAN=module.PLAN):
            check = C.compare(module.ROOT)
        for k,v in check.items():
            if k!='pairs':
                assert v==result[k]
        for i,(raw,z) in enumerate(zip(check['pairs'],result['pairs'],strict=True)):
            assert all(z[k]==v for k,v in raw.items())
            a,b = [_read(module.ROOT/str(i)/f'wrist-{arm}.json.gz') for arm in p['arms']]
            assert a['trial']['events'][:2]==b['trial']['events'][:2]
            assert z['n']==15 and z['first_flight_diff'] in ([],['gap'])
            assert z['full']==[True,True] and z['mae_mm'][0]<z['mae_mm'][1]
            if module==R:
                before,after = [a[k]['bounce'] for k in ('before','after')]
                assert before['g']==after['g'] and before['bias']==after['bias']
                assert z['initial_e']==before['e']!=after['e']==z['final_e']
                assert z['updates']==after['trials']>0
        assert result['passed']==result['matched']==(module==R)
    assert result['average_mm'][0]<.7*result['average_mm'][1]


def test_nominal_loss_and_failed_soft_gate():
    z = _read(S.ROOT/'summary.json')
    assert [r['first_different_command'] for r in z['pairs']]==[19,10,10,10]
    f = S.ROOT/'nominal/wrist-nominal.json.gz'
    assert _hash(f)==z['nominal_digest']
    assert z['nominal']==len(S.P.flights(_read(f)))==2
    assert _read(f)['trial']['reason']=='drop'
