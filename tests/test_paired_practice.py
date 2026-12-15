import numpy as np
from scripts.continual.paired_practice import RULE,decide,kernel,schedule,policy


def test_next_probe_and_unchosen_credits_cannot_drive_practice():
    rng = np.random.default_rng(53)
    x = rng.normal(size=(18,6))*.1
    y = rng.random((18,10))>.5
    w = kernel(x)
    actions,signals,_ = schedule(w,y,59)
    masked = np.column_stack((actions.astype(bool),np.ones(18,bool)))
    other = np.where(masked,y,~y)
    chosen,rewards,_ = schedule(w,other,59)
    np.testing.assert_array_equal(chosen,actions)
    np.testing.assert_array_equal(rewards,signals)
    changed = y.copy()
    changed[7:] = ~changed[7:]
    np.testing.assert_array_equal(schedule(w,changed,59)[0][:8],actions[:8])


def test_difference_and_tie_rule():
    z = np.zeros((1,RULE))
    c = np.zeros_like(z)
    assert decide(z,c)==RULE
    z[0,1],c[0,1] = 1,1
    assert decide(z,c)==1
    c[0,1] = 4
    assert decide(z,c)==RULE


def test_policy_never_uses_full_labels_unless_requested():
    selected = np.eye(RULE)[np.arange(103)%RULE]
    reward = selected.copy()
    def probe(full):
        return policy('active',np.ones((2,103)),selected,reward,full,1,36)
    np.testing.assert_array_equal(probe(reward),probe(-reward))
