import numpy as np
import pytest
from scripts.continual import depth_score as study,depth_contrast as contrast
from scripts.continual.depth_score import learner,ROOT,_read


def test_chosen_only():
    seen = []
    brain = learner.Memory('online')
    def award(i,j):
        assert i==len(seen)
        seen.append(j)
        return i!=2,i==0
    x = np.arange(4.)[:,None]
    chosen = study.run(brain,None,'online',x,[1,1,2,2],award)
    np.testing.assert_array_equal(chosen,seen)
    assert brain.count.sum()==19
    np.testing.assert_array_equal(brain.count.sum(0),[6,7,6])
    np.testing.assert_allclose(brain.distribution(x[0]).sum(1),1.)
    with pytest.raises(AssertionError):
        learner.outcome(False,True,2)


@pytest.mark.parametrize('mode,added',[('frozen',0),('faults',1),('wins',2),('global',3)])
def test_feedback(mode,added):
    m = learner.Memory(mode)
    x = np.zeros(1)
    for legal,target in ((True,True),(True,False),(False,False)):
        m.observe(x,0,2,legal,target)
    assert m.count.sum()==15+added
    if mode=='global':
        np.testing.assert_allclose(m.distribution(x),m.count/m.count.sum(1,keepdims=True))


def test_reports():
    saved = _read(ROOT/'results.json')
    assert saved.pop('cpu')>0
    assert study.report()==saved
    assert contrast.report()==_read(ROOT/'contrast.json')
    error = np.ones((3,5,3))
    assert contrast.decompose(error)==dict(common=3.,contrast=0.,total=3.)
