from collections import Counter

from scripts.experimental import tt432_multireturn_feedback as t
from scripts.experimental.tt19_view_full_game import digest_json


def test_independently_varied_full_start_roles_are_frozen_and_disjoint():
    p=t.enroll(); batches=p['practice_batches']
    assert len(batches)==8
    assert all(len({x['id'] for x in z})==6 and
               Counter(x['band'] for x in z)=={'new':2,'hard':2,'long':2} for z in batches)
    training={v['id'] for z in batches for v in z};valid={v['id'] for v in p['validation']}
    held={v['id'] for v in p['held']['assessment']}
    assert len(valid)==12 and len(held)==20 and not (training&valid or training&held or valid&held)
    assert len({v['id'] for z in batches for v in z if v['band']=='new'})==16
    assert len({digest_json({k:v for k,v in row.items() if k!='id'}) for row in p['held']['shots'].values()})==20


def test_successive_powered_legal_returns_matter_more_than_one_success():
    no=dict(own=0,power=0,stop='point')
    own1=dict(own=1,power=0,stop='point')
    power1=dict(own=1,power=1,stop='point')
    power4=dict(own=4,power=4,stop='point')
    power5=dict(own=5,power=5,stop='five_and_powered')
    assert t.reward(no)<t.reward(own1)<t.reward(power1)<t.reward(power4)<t.reward(power5)
    assert t.reward(power5)==t.reward(dict(power5,own=20,power=20))
    assert t.reward(dict(power1,stop='censored'))<t.reward(power1)


def test_validation_guard_keeps_incumbent_and_typical_opportunity():
    v=dict(power=[1,2,0,4,5],reward=3.1,median=2.,zeros=1,five=1,censored=0)
    success=dict(v,reward=4.5,power=[2,3,0,4,5])
    assert t.promote(v,v,success)
    assert not t.promote(v,success,v)
    assert not t.promote(v,v,dict(success,median=1.))
    assert not t.promote(v,v,dict(success,zeros=2))
    assert not t.promote(v,v,dict(success,five=0))


def test_committed_training_keeps_true_consecutive_seed_separate_from_deployment():
    s=t._read(t.BEST)
    assert s['completed'] and len(s['history'])==8
    a=t._read(t.ROOT/'audited-course.json')
    assert a['counts']['population_rollouts']==384
    assert a['counts']['validation_rollouts']==96
    assert not a['counts']['population_censored'] and not a['counts']['validation_censored']
    for n in (5,6):
        d=t._read(t.ROOT/f'development-seed-g{n}.json')
        assert d['origin_generation']==n
        assert d['demonstrated_case']['own']==d['demonstrated_case']['answer']==5
        assert not d['earlier_paid_case_loss']['opening_paid']
    assert s['selected_generation'] is None
