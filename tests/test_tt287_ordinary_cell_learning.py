import pytest

pytest.importorskip('mujoco')

from scripts.experimental import tt287_ordinary_cell_learning as course
from scripts.experimental.tt4_transfer_trial import _read


def row(offers, kind, returns=None):
    paid=sum(offers)
    return dict(placements={'delivered':[{'near_landed':b} for b in offers]}, score={
        'learner':paid,'opponent':len(offers),'returns':paid+len(offers) if returns is None else returns},
         events=[{'kind':kind}])


def test_resolution_keeps_every_natural_miss_at_boundary():
    d=course.resolved(row([True,True,False],'point'))
    assert (d['resolved'],d['paid'],d['misses'],d['unresolved'])==(3,2,1,0)


def test_unfinished_stock_timeout_is_not_a_fabricated_miss():
    d=course.resolved(row([True,False],'timeout'))
    assert (d['legal_offers'],d['resolved'],d['unresolved'],d['misses'])==(2,1,1,0)
    with pytest.raises(ValueError,match='complete|endpoint'):
        course.resolved(row([True,False],'legal_return'))


def test_entire_practice_reserve_and_held_are_disjoint_from_tt284():
    if not course.PLAN.exists() or not course.TT284.exists():
        pytest.skip('Physical roster has not been sealed')
    p=_read(course.PLAN); denied=_read(course.TT284)['assessment']; both=p['practice']+p['assessment']
    assert len({r['id'] for r in both})==len(both)==len(p['allocated_measurement_sha256'])
    assert not {r['id'] for r in both}&{r['id'] for r in denied}
    assert not {r[k] for r in both for k in ('seed','reply_seed')}&{r[k] for r in denied for k in ('seed','reply_seed')}
    assert not any('atlas_stratum' in r for r in both)


def test_follow_on_roster_is_unplayed_suffix_with_disjoint_held_starts():
    path=course.ROOT/'next-reserve.json'
    if not path.exists():
        pytest.skip('Follow-on roster has not been sealed')
    p=_read(course.PLAN); next_plan=course.reserve()
    i=next_plan['original_prospective_practice_ordinal_start']-1
    assert next_plan['practice']==p['practice'][i:]
    assert len({r['id'] for r in next_plan['assessment']})==course.N_HELD
    assert not {r['id'] for r in next_plan['assessment']}&set(next_plan['already_allocated_ids'])
    assert not (set(next_plan['held_measurement_sha256'].values()) & set(p['allocated_measurement_sha256'].values()))
    assert next_plan['after_tt287']==_read(path)['after_tt287']
