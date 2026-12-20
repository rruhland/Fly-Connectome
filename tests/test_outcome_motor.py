import numpy as np
from scripts.continual import outcome_motor as job


def test_group_writes_use_only_new_evidence_and_cannot_mutate_prior():
    g = np.eye(2)[None]
    b = np.array([[1.,0.]])
    prior = b,g,b
    groups = job.Groups(prior)
    assert groups.read('carry') is prior
    groups.add(prior,(None,2*g,b+2),True)
    current = groups.read('carry')
    np.testing.assert_allclose(current[0],(b+2)/2)
    groups.add(current,(None,current[1]+4*g,current[2]-1),False)
    groups.add(current,(None,current[1]+3*g,current[2]+4),True)
    np.testing.assert_allclose(groups.read('carry')[0],(b+3)/3)
    np.testing.assert_allclose(groups.read('miss')[0],(b-1)/5)
    np.testing.assert_allclose(groups.read('pooled')[0],(b+5/3)/(1+8/3))
    np.testing.assert_array_equal(g,np.eye(2)[None])
    assert groups.count.tolist()==[1,2]
