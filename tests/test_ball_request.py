import numpy as np
from scripts.continual import ball_request as skill


def test_effect_range():
    assert skill.lateral([.32],[0.])==1.
    assert skill.lateral([0.],[-2.])==-2.5


def test_faults_and_missing_effects():
    f = np.zeros((20,6))
    f[:,2] = .5
    actions = np.arange(20)[:,None,None]*np.ones((20,46,5))*.02
    goal = np.arange(20,dtype=float)
    goal[2] = np.nan
    banks = skill.memories(f,actions,-np.ones(20),goal,np.arange(20)>4)
    assert len(banks['wins'][1])==15
    assert len(banks['all'][1])==20
    assert len(banks['observed'][1])==19
    assert np.array_equal(banks['ignore'][1],banks['observed'][1])
    np.testing.assert_array_equal(np.sort(banks['shuffled'][0][:,-1]),banks['observed'][0][:,-1])
    limits = np.array([np.full(5,.08),np.full(5,-2.),np.full(5,2.)])
    def ignored(sign):
        return skill.command(banks['ignore'],'ignore',f[0],sign,np.zeros(5),limits)
    np.testing.assert_array_equal(ignored(-1),ignored(1))
