import numpy as np

from scripts.experimental import tt297_frozen_reproduction as trial
from scripts.experimental import tt297_frozen_report as report
from scripts.experimental.tt4_transfer_trial import _read


def test_assigned_panel_is_unstratified_all_eleven_and_concurrent_disjoint():
    doc=trial.checked()
    expected=doc['exact_assigned_measurements']
    assert len(doc['assessment'])==doc['inclusive_all_eligible']==len(expected)==11
    assert {p['id'] for p in doc['assessment']}=={int(x) for x in expected}
    assert len(set(expected.values()))==11
    assert len({p[k] for p in doc['assessment'] for k in ('seed','reply_seed')})==22
    assert not any('atlas_stratum' in p for p in doc['assessment'])
    assert set(expected.values()).isdisjoint(p['measurement_sha256'] for p in doc['concurrent'])
    assert doc['cap']>=201
    assert np.array_equal(doc['measurement_bounds'],_read(trial.original.PLAN)['measurement_limits'])


def test_same_plane_opening_regime_and_censoring():
    assert report.line_regime({'receive_line': {'xyz':[.29,-1.1,.87]}})=='right_wing/low'
    assert report.line_regime({'receive_line': {'xyz':[-.29,-1.1,1.16]}})=='left_wing/high'
    assert report.line_regime({'receive_line': None})=='unobserved_or_early_hit'
    assert report.request_class(dict(delivery=False,eligible=True),True,'timeout',False)=='unresolved_at_stop'
    assert report.request_class(dict(delivery=False,eligible=True),True,'point',False)=='far_failed_after_legal_feed'
    assert report.request_class(dict(delivery=False,eligible=False),True,'point',False)=='no_legal_feed'


def test_bounce_variety_handles_a_genuinely_blank_start():
    a=report.variety(dict(placements={'delivered':[]},events=[],shot={'id':1},score={'learner':0,'opponent':0}))
    assert a['offers']==a['bounce_box']['n']==0
    assert a['sequential_bounce_distance_m'] is None


def test_actual_complete_frozen_points_remain_exactly_paired():
    q=_read(report.OUTPUT)
    assert q['completed']==11
    assert q['roles']['coverage']['whole']['total']==42
    assert q['roles']['fifo']['whole']['total']==69
    assert q['paired_fifo_to_coverage']['actual_matched_pay']['all']=={'1_to_1':6,'0_to_0':3}
    for r in q['roles'].values():
        assert r['ledger_by_phase']['opening']=={'actual_ball':8,'no_legal_feed':2,'far_failed_after_legal_feed':1}
        assert r['whole']['at_least']['100']==0
    score=_read(report.WITNESS)['items']
    assert {v['own'] for v in score.values()}=={16,31}
    assert all(v['independent']['clearance']['penetration_samples']==0 for v in score.values())
