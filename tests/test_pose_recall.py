import numpy as np
from scripts.continual import pose_recall as learner,pose_recall_score as assessment
from scripts.continual import recall_games as live,recall_motor as motor


def test_experience_counts_and_clock_writes():
    frozen,online = motor.Motor(False),motor.Motor(True)
    q = np.array([0.,-1.4,-1.3,1.28,-.6,0.])
    x = [.05,.12,1.28,-.2,-4.,-.9]
    a,b = [m.choose(x,q,q) for m in (frozen,online)]
    np.testing.assert_array_equal(a[0],b[0])
    assert a[0].shape==(46,5) and abs(a[0]).max()<=.8
    for m in (frozen,online):
        assert m.params['source'].max()<=102 and m.params['won'].sum()==269
        assert not m.observe(None)
        assert m.observe([0.,-1.35,.91,0.,-3.,.8])
        assert not m.observe([0.,-1.35,.91,0.,-3.,.8])
    assert (frozen.observer.n,online.observer.n)==(103,104)
    for k,v in frozen.params.items():
        np.testing.assert_array_equal(v,online.params[k])


def test_blind_rule_ignores_outcomes_and_early_rules_exclude_later_examples():
    bank = motor.Motor().params
    other = dict(bank,won=~bank['won'],stable=~bank['stable'])
    q = np.r_[0.,-1.4,-1.3,1.28,-.6,0.,-1.4,-1.3,1.28,-.6]
    for f in bank['forecast'][::51]:
        for k,stop in (('eight',8),('thirtytwo',32),('metric',103)):
            j,_,_ = learner.retrieve(bank,f,q,k)
            assert bank['source'][j]<stop and bank['won'][j]
        a = learner.issue(bank,f,q,'blind',46)
        b = learner.issue(other,f,q,'blind',46)
        np.testing.assert_array_equal(a[0],b[0])
        assert a[1]==b[1]


def test_archive_decision_equivalence_and_paired_results():
    result = assessment.report()
    assert result['advance']
    assert sum(p['metric']['legal'] for p in result['panels'])==35
    assert sum(len(p['metric']['lost']) for p in result['panels'])==1
    assert live._read(live.ROOT/'export.json')['cues']==52


def test_adapter_restores_original_harness():
    old = live.run.motor
    with live.context():
        assert live.run.motor is motor and live.verify.motor is motor
        assert live.run.ROOT==live.ROOT
    assert live.run.motor is old and live.verify.motor is old
