import numpy as np
from scripts.continual import forward_coordination as learner,forward_coordination_trials as job


def test_map_posterior_uses_only_completed_motion():
    limits = np.array([[.08]*5,[-1.]*5,[1.]*5])
    commands = np.zeros((12,5))
    commands[:,0] = .3
    change = job.job.interface(1)
    path = learner.reconstruct(change[None],commands,np.zeros(5),limits)[0]
    m = learner.Map('raw',(None,None))
    np.testing.assert_array_equal(m.read(),np.eye(5))
    m.update(path,np.zeros(5),commands,limits)
    assert np.linalg.norm(m.read()-change)<np.linalg.norm(np.eye(5)-change)
    assert np.linalg.eigvalsh(m.cov).min()>0
    assert m.cov[20,20]<m.cov[21,21]


def test_reproduce_forward_and_check_controls():
    assert job.report()==job._read(job.ROOT/'results.json')
