import numpy as np
from scripts.continual import active_switch_trials as trial,active_switch_score as score


def test_driver_hides_reference_and_maps_delivered_action():
    class Actor:
        def point(self):
            pass

        def step(self,paid,x,q):
            return np.array([.1,.8,-.08,.7,-.4])

    driver = trial.Driver(Actor(),1)
    driver.point()
    delivered = driver.step(False,None,None,None)
    assert np.max(abs(delivered))<=.8
    assert not np.array_equal(delivered,driver.issued[0])
    np.testing.assert_array_equal(delivered,driver.step(False,None,None,np.ones(5)))


def test_rebuild_all_active_games():
    assert score.report()==score._read(trial.ROOT/'results.json')


def test_independent_history_and_streak_carry():
    from scripts.continual import switch_diagnosis as diagnosis
    assert diagnosis.report()==trial._read(trial.ROOT/'diagnosis.json')
    d = trial._read(trial.ROOT/'live-0.json.gz')
    g, = [g for g in d['games'] if any(p['reason']=='opponent_miss' for p in g['points'])]
    a,b = g['points']
    assert a['closing_count']==b['opening_count']==1
    assert b['closing_count']==3 and len(b['counted_times'])==2
