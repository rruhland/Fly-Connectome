from scripts.experimental import tt349_forecast_factorization as s
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_exact_signed_reference_and_isolated_factor_clocks():
    p=s.seal();d=_read(s.FACTORS)
    assert d['protocol']==_hash(s.PLAN) and d['offline_evaluator_only']
    assert [r['tick'] for r in d['rows']]==p['model_clocks']==[162,166,170]
    for r in d['rows']:
        assert r['same_commands_convention']['public_ref_history_error']==0
        assert r['diagnostic_only_public_native_state_gap']['blade_world_center_m']<1.e-11
        assert all(q['signed_command_diff_max_before_hit']<1.e-10 for q in r['roles'].values())
    a,b,c=d['rows']
    assert not a['roles']['public']['touch'] and a['roles']['velocity']['touch']
    assert a['roles']['position_velocity']['legal']
    assert b['roles']['public']['touch'] and not b['roles']['public']['legal']
    assert c['roles']['all_oracle']['touch'] and not c['roles']['all_oracle']['legal']


def test_genuine_untouched_case_received_alternate_issued_motion_without_oracle():
    x=_read(s.PROBE)
    assert x['protocol']==_hash(s.PLAN) and not x['oracle_inputs_used']
    a,b=x['actual_training']['rows']
    assert a['incoming']==b['incoming'] and a['matched'] and b['matched']
    assert a['changed_exact_frames']==0 and b['changed_exact_frames']==27
    assert not a['touch'] and not b['touch'] and not b['paid'] and not b['missing_eligible_far']
