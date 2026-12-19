import numpy as np
from scripts.continual import survey_steering as job


def test_steering_preserves_survey_and_axis():
    axis = np.array([0.,.6,.8])
    v = np.array([.12,-.03,-.72])
    bias = np.array([.1,.2,.3])
    for role,factor in [('intact',1.),('reverse',-1.),('survey',0.),('simple',.5)]:
        change = job.adjust(role,axis,v,-1.)
        np.testing.assert_allclose(change@axis,0.,atol=1.e-12)
        t = v-axis*(v@axis)
        np.testing.assert_allclose(t+bias+change,factor*t+bias)


def test_roll_drift_factorial():
    configs = [job.condition(i) for i in range(4)]
    assert len({(roll,release[1][0]) for _,roll,(release,_) in configs})==4
    assert all(rig=='high' and physics==configs[0][2][1] for rig,_,(_,physics) in configs)
