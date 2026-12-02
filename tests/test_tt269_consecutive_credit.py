import numpy as np

from scripts.experimental import tt269_consecutive_credit as pilot
from scripts.experimental.tt4_transfer_trial import _read


def point(paid, finished=True):
    return dict(placements={'delivered':[{'near_landed':k} for k in paid]},
                events=[{'kind':'point' if finished else 'legal_return'}], score={'learner':sum(paid)})


def test_delay_requires_actual_next_delivery_and_outcome():
    assert [r[2] for r in pilot.labels(point([True,True,False]))] == [1,0]
    assert [r[2] for r in pilot.labels(point([True]))] == [None]
    assert [r[2] for r in pilot.labels(point([True,False],False))] == [None]
    assert [r[2] for r in pilot.labels(point([False]))] == []


def test_one_real_positive_can_change_only_one_local_unprotected_slot():
    c = np.zeros(16)
    options = [(np.full((21,6),i),True) for i in range(11)]
    cue = dict(motion=pilot.fingerprint(options[7][0]),context=c.tolist(),value=1)
    select = pilot.DelayedReadout([cue])
    offered, decision = select.choose(options,c,7)
    assert offered[:2] == [0,1] and len(offered) == 7
    assert decision['inserted'] == 7 and decision['displaced'] == 6
    assert select.choose(options,c+10,7) == (list(range(7)),None)
    assert pilot.DelayedReadout([dict(cue,value=0)]).choose(options,c,7) == (list(range(7)),None)


def test_archived_roles_use_true_distinct_returns_and_no_unobserved_penalty():
    d = _read(pilot.CREDIT)
    assert len(d['events']) == 31
    assert {x:sum(e['value']==x for e in d['events']) for x in (1,0,None)} == {1:26,0:4,None:1}
    assert len(d['rows']) == 128 and d['unknown_fragments'] == 5
    assert all(r['value'] is not None for r in d['rows'])


def test_actual_comparison_reordered_candidates_without_changing_play():
    source, variant = [_read(pilot.ROOT/(k+'.json.gz')) for k in ('immediate','delayed')]
    assert len(source['rows']) == len(variant['rows']) == 4
    assert sum(len(row['tt269_edits']) for row in variant['rows']) == 4
    for a,b in zip(source['rows'],variant['rows'],strict=True):
        for key in ('actions','events','placements','score','memory'):
            assert a[key] == b[key]
