import numpy as np

from scripts.experimental import tt292_face_curriculum as c
from scripts.experimental.tt4_transfer_trial import _read


def test_sealed_stage_keeps_lateral_range_and_restores_speed_and_height():
    p=c.checked()
    ids=[]
    for stage, cards in p['stages'].items():
        ids += [d['id'] for d in cards]
        for d in cards:
            a=c.menu(d,0,stage)
            assert len(a)==3 and sorted(r['rank'] for r in a)==[0,1,2]
            for r in a:
                lo,hi=np.asarray(p['windows'][stage]).T
                assert np.all(np.asarray(r['target'])>=lo)
                assert np.all(np.asarray(r['target'])<=hi)
            assert c.menu(d,1,stage)==c.ORDINARY(d,1)
    assert len(ids)==len(set(ids)) and not set(ids)&{4944,11500,10756}
    assert [a['id'] for a in p['held']]==[4944,11500]
    lo=np.asarray([c.WINDOWS[k][3] for k in c.STAGES])[:,0]
    z=np.asarray([c.WINDOWS[k][2] for k in c.STAGES])[:,0]
    assert np.all(np.diff(lo)>0.) and np.all(np.diff(z)<0.)


def test_missing_or_unobserved_departure_is_not_a_face_lesson():
    assert c.public_entry([])['status']=='not_seen'
    f=[dict(tick=i,x=[-.14,-1.12,1.02,-.05,-3.,0.],blade=[-.14,-1.55,1.04],normal=[0.,1.,0.])
       for i in range(9)]
    assert c.public_entry(f)['status']=='censored_outgoing'


def test_actual_easy_availability_and_acquired_motor_rows_are_separate():
    a=_read(c.RESULTS)
    assert a['availability']['frozen']['qualified']==a['stage'][0]['qualified']==4
    assert a['availability']['frozen']['snippets']==0
    assert a['stage'][0]['snippets']==23
    assert a['stage'][0]['passed']
    both=[r for r in a['availability']['paired'] if r['same_opening']]
    assert len(both)==4
    assert all(r['opening_payment']==[True,True] for r in both)


def test_physical_progression_and_exact_negative_full_transfer():
    rows=_read(c.RESULTS)
    assert [a['qualified'] for a in rows['stage']]==[4,5,5]
    assert sum(a['snippets'] for a in rows['stage'])==73
    assert np.all(np.diff([x['receive_speed_median_mps'] for x in rows['stage']])>0.)
    assert np.all(np.diff([x['receive_height_median_m'] for x in rows['stage']])<0.)
    prove=_read(c.ROOT/'credit-and-delivery-audit.json')
    assert prove['actual_novel_rows_retained']==73
    assert all(a['exact_commands'] and a['exact_events'] for a in prove['ordinary_frozen_holdout'])
    assert all(a['same_opening'] and a['opening_touch']==[False,False] and a['opening_payment']==[False,False]
               for a in rows['held']['paired'])
    assert sum(a['whole_counts']['unresolved_by_practice_cap'] for a in prove['stages'])==11
    assert not any(a['whole_counts'].get('eligible_far_did_not_deliver',0) for a in prove['stages'])
