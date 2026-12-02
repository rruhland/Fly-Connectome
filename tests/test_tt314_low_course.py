from copy import deepcopy

from scripts.experimental import tt314_low_course as trial


def test_commissioning_keeps_all_qualified_original_order_and_outcome_is_not_a_filter():
    gate=trial.commission.seal()
    picked,blocked=trial.qualified(trial.COMMISSION,gate)
    assert len(picked)==12 and len(blocked)==12
    assert [q['card'] for q in picked]==[gate['cards'][q['source_ordinal_zero_based']] for q in picked]
    assert [q['source_ordinal_zero_based'] for q in picked]==sorted(q['source_ordinal_zero_based'] for q in picked)


def test_independent_held_roster_and_corrected_native_receipt_remain_pinned():
    p=trial.checked(trial.HELD_PLAN)
    gate=trial._read(trial.TT315/'protocol.json')
    frozen=trial._read(trial.TT315/'held.json')
    actual,omitted=trial.qualified(trial.TT315/'practice.json.gz',gate)
    assert len(omitted)==8 and len(actual)==16
    assert [r['card'] for r in actual]==frozen['cards']==p['assessment']
    assert [r['incoming_sha256'] for r in actual]==[r['incoming_sha256'] for r in p['first']]
    assert {c['id'] for c in p['assessment']}.isdisjoint(c['id'] for c in trial.checked(trial.PLAN)['practice'])


def test_stationary_match_is_upstream_of_a_real_early_touch():
    far={'kind':'contact','side':-1,'time':.25}
    sep={'kind':'separation','collider':'rival_racket','time':.26,'ball':[.24,1.4,.99]}
    bounce={'kind':'legal_return','side':-1,'time':.7,'ball':[.32,-.5,.78]}
    earned=dict(leg=0,far_contact=far,near_bounce=bounce,near_contact=None)
    r=dict(placements={'delivered':[earned]},events=[far,sep,bounce])
    altered=deepcopy(r)
    altered['placements']['delivered'][0]['near_contact']={'time':.92,'ball':[.36,-1.46,.975]}
    result=trial.exact_first(altered,r)
    assert result['same'] and all(result['components'].values())
    altered['events'][1]['ball'][2]=.991
    assert not trial.exact_first(altered,r)['same']
    altered['placements']['delivered']=[]
    assert trial.exact_first(altered,r)['reason']=='first_legal_arrival_absent'
