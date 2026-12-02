from scripts.experimental import tt324_mixed_later_course as t
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_fixed_first_and_fallback_suffix_and_disjoint_allocations():
    p=t.checked(); assert len(p['practice'])==12
    assert len(p['assessments']['right']['assessment'])==16
    assert len(p['assessments']['left']['assessment'])==6
    ci=p['practice'][0]
    assert t.menu(ci,0)==t.FIRST.menu(ci,0)
    for i in range(1,29):
        m=t.menu(ci,i); original=t.ORDINARY(ci,i)
        assert m==t.menu(ci,i) and len(m)==len(original)
        assert m[3:]==original[3:]
    mixed={v['id'] for v in p['assessments']['mixed']['assessment']}
    assert len(mixed)==8 and not mixed&{v['id'] for v in p['practice']}


def test_commission_has_true_low_right_but_no_left_and_stops_without_training():
    p=_read(t.COMMISSION); q=t.checked()
    assert p['protocol']==_hash(t.PLAN) and p['complete'] and not p['opens']
    assert len(p['rows'])==12 and len(p['cases']['right'])==4 and not p['cases']['left']
    assert all(r['exact_previous_paid'] and r['later']['tt324']['actual_timed_or_contact'] for r in p['rows'])
    assert all(r['positions']['requested'][1]['selected_index']>=3 for r in p['rows'] if r['forced_component']=='left')
    assert not t.BOUNDARY.exists()
