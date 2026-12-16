import numpy as np
from scripts.continual import drop_velocity as skill, drop_velocity_score as score


def test_gravity_deadline_without_true_release_velocity():
    ticks = np.arange(1,7)
    z = 1.4-.2*ticks/60-4.905*(ticks/60)**2
    tick,incoming = skill.arrival(list(zip(ticks,z)),1.1)
    np.testing.assert_allclose(1.4-.2*tick/60-4.905*(tick/60)**2,1.1)
    np.testing.assert_allclose(incoming,-.2-9.81*tick/60)


def test_reissued_first_flights():
    assert score.report()==score._read(score.ROOT/'results.json')
