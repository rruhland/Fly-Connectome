import numpy as np
from scripts.continual import joint_coupling as learner,joint_coupling_score as score


def test_encoder_history_drives_the_next_estimate():
    model = learner.Map('raw',None)
    np.testing.assert_array_equal(model.read(),np.eye(5))
    u = np.zeros((12,5))
    u[:,2] = .01
    q = np.outer(np.arange(13),[0.,.004,.01,0.,0.])
    model.update(q,np.zeros(5),u,np.outer([1.,-1.,1.],np.ones(5)))
    assert 0<model.read()[1,2]<.40


def test_reconstruct_commands_and_compare_earlier_controls():
    assert score.report()==score._read(score.ROOT/'results.json')
