from scripts.experimental import tt390_switchback as recovery
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_physical_switchback_did_not_reset_or_use_a_hidden_delay_signal():
    p=_read(recovery.PLAN); t=_read(recovery.RESULT)
    assert t['protocol_sha256']==_hash(recovery.PLAN)
    assert p['start_sample_counter']==p['acquired_timing']['samples']==414
    assert t['first_recovery']==t['last_recovery']
    clock=t['first_recovery']
    assert (clock['launch'],clock['clock'],clock['informative_samples_since_switch'])==(14124,68,15)
    assert (clock['from_clock_delay'],clock['to_clock_delay'])==(2,0)
    a=t['phases']['practice']['comparisons'];b=t['phases']['held']['comparisons']
    assert len(a)==len(b)==8 and not a[0]['exact_commands']
    assert a[0]['actual_full_scores']==[[0,1],[0,1]]
    assert all(x['exact_commands'] and x['exact_native_events'] and x['exact_public_optics_and_encoders'] for x in a[1:]+b)
    assert not t['phases']['held']['active_updates']
