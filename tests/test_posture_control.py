import numpy as np
from scripts.continual import posture_control as trial,posture_control_score as check


def test_matched_sequences_before_each_release():
    for g in range(4):
        for name in trial.MODES:
            schedule = trial.schedule(name,g)
            np.testing.assert_allclose(check.independently(name,g),schedule,rtol=0,atol=1.e-12)
            m = trial.Control(schedule)
            assert m.read()==0.
            for i in range(8):
                m.learn(None)
                assert m.read()==schedule[i+1]


def test_setting_restores_controller():
    config = trial.base.ROOT,trial.base.condition,trial.pilot.Calibration
    with trial.setting('constant'):
        assert trial.base.ROOT==trial.ROOT/'constant'
    assert (trial.base.ROOT,trial.base.condition,trial.pilot.Calibration)==config
