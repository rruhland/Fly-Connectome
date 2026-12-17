import numpy as np
from scripts.continual import joint_play_trials as trial,joint_play_score as audit


def test_width_is_twice_radius_and_reversal_has_memory():
    ref = np.zeros(5)
    u = np.tile([.5,-.1,-.1,-.1,-.1,.2],(5,1)).T
    y = trial.deliver(ref,np.ones(5),u,np.full(5,.15))
    np.testing.assert_allclose(y[:,0],[.35,0.,0.,0.,-.1,0.],atol=1.e-12)
    np.testing.assert_allclose(trial.deliver(ref,np.ones(5),u,ref),u,atol=1.e-12)


def test_bounded_compensation_inverts_unsaturated_grid_motion():
    ref = np.zeros(5)
    unit = trial.skill.PERIOD
    limits = np.tile([.09,-1.,1.],(5,1)).T
    r = unit*np.arange(1,6)
    u = np.tile([5.,-8.,12.,0.,-2.],(5,1)).T*unit/.09
    sent = trial.policy.pursue(ref,limits,u,r)
    y = trial.deliver(ref,limits[0],sent,r)
    np.testing.assert_allclose(y,u,atol=1e-12)
    assert not np.allclose(sent,u)


def test_decision_requires_support_on_both_panels():
    d = audit._read(audit.ROOT/'results.json')
    assert d['decision']==audit.assess(d['groups'])
    assert not d['decision']['support']
    assert not d['decision']['learned']
