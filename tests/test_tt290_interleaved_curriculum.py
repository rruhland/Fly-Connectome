import pytest

from scripts.experimental import tt290_interleaved_curriculum as t
from scripts.experimental.tt290_resume import checked
from scripts.experimental.tt290_curriculum_report import doses, retained, OUT, VERIFY
from scripts.experimental.tt4_transfer_trial import _read


def test_shared_nominal_roster_is_independent_of_new_course():
    d=checked(); c=t.normal.checked()
    assert d['assessment']==c['assessment'] and d['practice']==c['practice']
    assert d['source_digest']==c['source_digest'] and d['start_serial']==c['start_serial']
    assert d['cap']==c['normal_cap']==240
    assert not {v['id'] for v in d['assessment']}&{v['id'] for v in d['practice']}


def test_prescribed_inner_attempts_are_bounded_and_deterministic():
    c=_read(t.PLAN)['practice'][2]
    for budget in (1,3,8):
        ids=[j for j in range(120) if t.menu(c,j,budget)[0].get('lesson_profile')==t.CORE]
        assert ids==[j for j in range(120) if t.inner_coin(c,j)][:budget]
        for j in ids:
            q=t.menu(c,j,budget)
            assert len(q)==1 and q[0]['target']==list(t.inner.draw(c,j)) and q[0]['sector']=='core'
    for j in range(6):
        assert t.menu(c,j,0)==t.ORIGINAL(c,j)


@pytest.mark.parametrize('n,resolved,phase',[(0,0,'mixed'),(3,15,'mixed'),(4,15,'wide'),(3,16,'wide')])
def test_phase_opens_at_predeclared_complete_point_boundary(n,resolved,phase):
    assert t.point_phase(n,resolved)==phase


def test_match_total_but_keep_pure_wide_guards():
    assert not t.finished(63,32,2)
    assert not t.finished(64,31,2)
    assert not t.finished(64,32,1)
    assert t.finished(64,32,2)


def test_real_memory_boundary_keeps_every_start_and_counts_only_observed_transitions():
    p=checked(); h=_read(t.LIVE); b=_read(t.BOUNDARY)
    assert h['cards']==p['practice'] and len(h['rows'])==b['actual_starts']==16
    assert t.progress(h['rows'])==(68,54,12,4)
    assert not t.finished(*t.progress(h['rows'][:-1])[:3])
    assert all(r['tt290']['phase']=='mixed' for r in h['rows'][:4])
    assert all(r['tt290']['phase']==t.WIDE and r['tt290']['inner_requests']==0 for r in h['rows'][4:])
    q,earned=doses(h,True)
    assert q['requested_and_delivered']['inner']==dict(requested=4,legally_fed=4,actual=4,no_legal_feed=0,far_failure_after_legal_feed=0)
    assert q['transitions']['verified_borrowed_inner_to_outer']['offered']==1
    assert q['transitions']['verified_borrowed_inner_to_outer']['starts']==[7397]
    a=retained(t.LIVE,earned,p['start_serial'])
    assert (a['prior'],a['inserted_and_still_retained'])==(505,263)
    assert a['classes']['mixed/inner']==dict(fragments=12,actual_legal_returns=3,distinct_starts=2)


def test_complete_unchanged_wide_examination_not_improved_over_ordinary():
    r=_read(OUT)
    assert tuple((m['own_total'],m['median']) for m in r['held'].values())==((62,2.5),(138,6.5),(86,2.5))
    assert all(len(m['scores'])==12 and m['actual_delivery_accounting']['far_failure_after_legal_feed']==1
               for m in r['held'].values())
    assert r['mixed_vs_entrance']['without_largest_gain']['delta']['sum']==1
    assert r['mixed_vs_ordinary']['without_largest_abs']['delta']['sum']==-27
    assert r['mixed_vs_ordinary']['matched_actual_pay']=={'1_to_0':1,'1_to_1':11,'0_to_0':1}
    assert r['mixed_vs_entrance']['matched_after_previous_common_outer_paid']=={'1_to_1':2,'0_to_0':1}
    proof=_read(VERIFY)
    assert proof['first_exact_new_paid_match'] is None
    assert proof['same_miss_as_verified_entrance']['against_ordinary']['id']==10756
    assert proof['same_miss_as_verified_entrance']['exact_mixed_equals_entrance_actions_events_placements_scores']
