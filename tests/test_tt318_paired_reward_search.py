import numpy as np

from scripts.experimental import tt318_paired_reward_search as method, tt318_empirical_basis as body
from scripts.experimental import tt318_opening_analysis as analysis, tt318_zero_and_symmetric as zero
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_two_modes_fit_only_public_attained_body_and_preserve_rails():
    d=_read(body.BASIS); modes=np.asarray(d['two_modes']); assert modes.shape==(5,2)
    np.testing.assert_allclose(modes.T@modes,np.eye(2),atol=1e-12)
    assert d['samples']>100 and d['releases']>=8
    w=np.array([.80,-.80,.30,.10,-.30]); z=body.mix(w,np.zeros(5),.1,.3)
    np.testing.assert_array_equal(w,z)
    for s in (-1,1): assert np.max(abs(body.mix(w,s*modes[:,0],.15,.25)))<=.8


def test_initial_pairs_balance_directions_share_law_and_do_not_intersect_reserve():
    p=method.checked(); script=method.schedule(p,'initial','signs')
    assert len(script)==24 and len(p['initial_cases'])==12
    assert all(script[k]['node']==script[k+1]['node'] and {script[k]['sign'],script[k+1]['sign']}=={-1,1}
               and script[k]['coordinate']==script[k+1]['coordinate'] for k in range(0,24,2))
    assert p['coordinate_blocks'][:12].count(0)==p['coordinate_blocks'][12:].count(0)==6
    future= [x for v in p['invites'].values() for x in v]
    assert len(future)==len({z['id'] for z in future})==56
    assert all(c['id']%16==12 for c in future)
    assert not set(c['id'] for c in future)&{t['node']['card']['id'] for t in script}


def test_fixed_zero_binary_answer_signal_and_leave_release_direction():
    demo=[dict(coordinate=a,difference=v,eligible_measurement=True) for a,v in [(0,1),(0,1),(0,0),(1,-1),(1,0)]]
    d=method.directions(demo)
    assert d[0]['wins_positive']==2 and d[0]['sign_stable_to_omitting_any_release']
    assert d[1]['wins_negative']==1 and not d[1]['sign_stable_to_omitting_any_release']
    for r in demo: r['difference']=0
    assert not any(d['discordant'] or d['sign_stable_to_omitting_any_release'] for d in method.directions(demo))


def test_all_physical_pairs_actuated_but_reward_sign_and_update_were_zero():
    p=_read(method.PILOT); a=_read(body.DRY); hold=_read(analysis.OUT)
    assert a['measured_start_count']==[3,3] and a['actual_body_pass'] and a['rewards_billed']==0
    assert p['protocol']==_hash(method.PLAN) and p['actual_distinct_signed_pairs']==12
    assert p['regulation_reward_discordance']==0 and p['theta']==[0.,0.] and not p['advance']
    assert hold['first_own_paid_answer_stock_to_signed']=={'1_to_0':4,'1_to_1':14,'0_to_0':4,'0_to_1':2}
    assert hold['newly_answered_release_ids']==[11429]
    assert hold['previously_answered_release_ids_lost_on_one_or_more_signs']==[10663,4337]
    assert hold['actual_cue_vs_initial_search_ticks']['min']==4 and hold['actual_cue_vs_initial_search_ticks']['max']==10


def test_exact_zero_and_two_distinct_legal_replies_at_same_low_input():
    q=_read(zero.RESULT); v=q['own_receipts']
    assert q['zero_action_event_placement_exact'] and len({w['exact_first_arrival'] for w in v})==1
    assert [w['answer'] for w in v]==[False,True,True] and all(w['strict_low'] for w in v)
    assert [w['commands_different_from_same_state_ordinary'] for w in v]==[0,23,23]
    assert q['two_nonzero_sign_comparison']['largest_precontact_blade_center_distance_m']>.015
    assert q['two_nonzero_sign_comparison']['distinct_issued_u']>1.
    assert sum(w['clearance']['samples'] for w in q['independent_native_replays'])==3883
    assert not any(w['clearance']['penetration_samples'] for w in q['independent_native_replays'])
