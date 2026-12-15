import numpy as np
from scripts.continual import shoulder_recovery_score as study


def test_only_shoulder_changes_and_slew_bounded():
    rng = np.random.default_rng(187)
    commands = rng.uniform(-.5,.5,size=(46,5))
    limits = np.array([[.08]*5,[-3.]*5,[3.]*5])
    start = np.array([0.,-1.6,-1.3,.8,0.])
    changed = start.copy()
    changed[1] = -.35
    out = study.job.command(commands,start,changed,limits,11)
    assert abs(out).max()<=.8
    np.testing.assert_allclose(out[:,[0,2,3,4]],commands[:,[0,2,3,4]],atol=1e-12)
    assert np.isclose(changed[1]+.08*out[:3,1].sum(),study.job.GOAL)


def test_replay_reference_deadlines_and_losses():
    r = study.report()
    assert r==study._read(study.ROOT/'results.json')
    assert r['hard']['n']==7 and r['deep']['n']==21 and not r['passed']
    assert all(c['timing']['advance_high']==21 for c in r['cases'].values() if c['hard'])
