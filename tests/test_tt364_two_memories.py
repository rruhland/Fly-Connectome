import numpy as np

from scripts.experimental import tt364_two_memories as k
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_only_stock_accepted_nominal_legality_is_a_vote_candidate():
    assert not k.choice(None)
    assert not k.choice(dict(legal_trials=2,chosen=None,score=-1.58))
    assert not k.choice(dict(legal_trials=0,chosen='demo',score=-1.58))
    assert not k.choice(dict(legal_trials=2,chosen='demo',score=np.nan))
    assert k.choice(dict(legal_trials=1,chosen='demo',score=1.64,robust=0))


def test_independent_rotated_reserve_precedes_blind_execution():
    p=k.seal()
    assert len(p['held']['assessment'])==8 and p['available_unplayed']>=8
    assert len(set(p['held_input_raw'].values()))==8
    assert all(x['id']%16==12 for x in p['held']['assessment'])
    assert not set(p['held_input_raw']) & {str(x['id']) for x in p['cases']}
    assert p['budget']=={'attempts_per_receive':2,'native_candidates':128,'cpu_s_per_attempt':.48}


def test_actual_complementary_and_protected_targets_all_answered():
    from scripts.experimental.tt364_two_memory_report import known_action_identity
    d=_read(k.ROOT/'known.json')
    assert d['protocol_sha256']==_hash(k.PLAN) and d['complete'] and d['passes']
    assert len(d['rows'])==4
    controlled=d['rows'][1]
    assert controlled['id']==6653 and controlled['prefix']=='carried'
    assert not controlled['arms']['placebo']['paid'] and controlled['arms']['combined']['paid']
    accepted=[x for x in controlled['arms']['combined']['attempts'] if x['accept']]
    assert len(accepted)==1 and accepted[0]['tick']==670
    assert (accepted[0]['primary']['robust'],accepted[0]['ordinary']['robust'])==(1,2)
    equal=known_action_identity(k.seal(),d)
    assert len(equal)==2 and all(x['actual_signed_prefix_equal'] and x['all_current_native_events_equal'] for x in equal)


def test_fresh_selector_conserves_every_incumbent_action_but_has_no_novel_save():
    d=_read(k.ROOT/'results.json')
    assert d['protocol_sha256']==_hash(k.PLAN) and d['held_status']=='complete'
    assert not d['held_gate']['passed']
    assert d['held']['combined']['total']==[42,50] and d['held']['ordinary']['total']==[36,44]
    assert d['selector']['totals']['attempts']==14 and d['selector']['totals']['adopted']==0
    assert d['selector']['shadow_outcomes']=={'shadow_weak':13,'shadow_strong_not_lower_score':1}
    assert d['terminal_fault_search_evidence']['combined']['counts']['searched_but_zero_nominal_legal']==6
    assert all(r['signed_controls_identical'] and r['native_events_identical']
               for r in d['incumbent_combined_native_identity'])
