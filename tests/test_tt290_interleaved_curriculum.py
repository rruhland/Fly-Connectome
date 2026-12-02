import pytest

from scripts.experimental import tt290_interleaved_curriculum as t
from scripts.experimental.tt290_resume import checked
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
