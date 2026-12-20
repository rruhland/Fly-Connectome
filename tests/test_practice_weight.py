import numpy as np
from scripts.continual import practice_weight as job,outcome_reuse as repeat


def test_normalization_leaves_base_and_next_sample_scale_fixed():
    prior = np.array([2.,-1.])
    increments = np.array([[2.,1.],[3.,1.],[4.,-1.]])
    won = np.array([True,False,True])
    for role,addition in [('success',[3.,0.]),('miss',[3.,1.]),('equal',[3.,1/3]),('counted',[9/560,1/560])]:
        np.testing.assert_allclose(job.blend(prior,increments,won,role),prior+addition)
    np.testing.assert_array_equal(prior,[2.,-1.])


def test_equal_pairs_exclude_the_failed_opening_and_earlier_returns():
    masks = repeat.masks([0,2,1])
    expected = dict(success=[1,2,4],miss=[0,3,5],last=[2,4],fault=[3,5],pooled=list(range(6)))
    for k,mask in masks.items():
        assert np.flatnonzero(mask).tolist()==expected[k]
