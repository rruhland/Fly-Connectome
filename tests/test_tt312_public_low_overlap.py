from pathlib import Path

import numpy as np

from scripts.experimental import tt312_public_low_overlap as experiment
from scripts.experimental import tt312_attained_transfer as physical
from scripts.experimental import tt312_attained_dry_check as dry
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_nominations_are_true_low_answered_and_grouped_by_release():
    p=experiment.checked(); spec={experiment.spec(v):v for v in p['cases']}
    for i, rounds in p['targets'].items():
        assert len({r[1] for r in rounds})>=3
        assert all(str(r[1])!=i for r in rounds)
        for r in rounds:
            v=spec[tuple(r)]; assert v['contact_center_xyz'][2]<1 and v['later_powered_reply']
            assert v['outcome']=='paid' and v['role']=='donor'
    c=spec[experiment.STOPPED[0]]
    assert c['outcome']=='paid' and c['verdict_low_touch'] and not c['later_powered_reply']
    for s in experiment.CONTROLS[1:]:
        assert spec[s]['outcome']=='no_touch' and spec[s]['flight']['low']=='throughout'
    assert p['inputs'][str(experiment.NATIVE)]==_hash(experiment.NATIVE)


def test_public_query_and_distinct_motion_do_not_read_native_or_outcome_keys():
    q=dict(q=np.zeros(5),qd=np.zeros(5),lag=np.zeros(5),forecast=np.zeros(6),
           future_joint=[0.,.1,.2,.3,.4],future_blade=[0.,0.,0.])
    r=dict(q,forecast=np.array([0.,0.,.31,0.,0.,0.]),future_joint=[.10,.2,.3,.4,.5],
           future_blade=[.024,0.,0.],actual_lead_ticks=10000,case='noise',paid=True)
    assert experiment.compare_cue(q,r)==(.5,[0.,0.,0.])
    assert experiment.actual_distinct(q,r)['distinct']
    r['paid']=False;r['case']='not-a-feature';r['actual_lead_ticks']=0
    assert experiment.compare_cue(q,r)==(.5,[0.,0.,0.])
    assert experiment.actual_distinct(q,r)['distinct']


def test_only_one_target_passed_original_gate_and_no_answered_gain_opened_held_games():
    p=_read(experiment.RESULT); q=_read(physical.RESULT)
    assert p['protocol_sha256']==_hash(experiment.PLAN)
    assert p['nominatable_targets']==[['tt307/after',12799,2]]
    assert [v['matched_release_count_at_best'] for v in p['targets']]==[3,4]
    assert p['targets'][1]['earliest_pass']['target']['t']==242
    assert q['plan_sha256']==_hash(physical.PLAN)
    assert not q['answered_exact_gain'] and not q['open_independent_full_games']
    clips=q['clips']; assert all((v['own'],v['far'],v['paid'],v['answered'])==(2,3,False,False) for v in clips.values())
    assert all(v['touched']['ball'][2]<1. for v in clips.values())
    assert clips['stock']['depart']['velocity'][1]<0<clips['nearest']['depart']['velocity'][1]<clips['composed']['depart']['velocity'][1]
    proof=[v['clearance'] for v in q['independent_native'].values()]
    assert sum(p['samples'] for p in proof)==7391 and not any(p['penetration_samples'] for p in proof)


def test_same_state_dry_difference_does_not_reopen_failed_gate():
    p=_read(dry.PLAN); q=_read(dry.RESULT); a,b=q['branches']
    assert a['source_before']==b['source_before'] and a['exact_same_native_prefix']==b['exact_same_native_prefix']
    assert p['paired_observed_relative_motion']['delta_blade_m']>.050
    assert q['measured']['native_distance_m']<.010 and not q['sealed_preflight_pass_unchanged']
    assert len(a['controls'])==len(b['controls'])==6 and not any(r['direct_contact_or_credit'] for r in (a,b))
