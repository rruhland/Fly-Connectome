from types import SimpleNamespace
import numpy as np
import pytest
from scripts.continual import drive_switch as job,drive_observer as observer
from scripts.continual import drive_transfer_score as transfer,drive_observer_score as first


def test_queue_hypothesis_matches_applied_rates():
    rng = np.random.default_rng(234)
    u = rng.uniform(-.8,.8,(3,12,5))
    ref = rng.uniform(-.05,.05,(3,5))
    lim = np.tile(np.array([.04,-.05,.05])[:,None],(1,5))
    for lag,r in zip((0,2),observer.histories(ref,u,lim)):
        a = job.deliver(u,lag)
        np.testing.assert_array_equal(a[:,:lag],0)
        for i in range(3):
            np.testing.assert_array_equal(job.references(a[i,:5],ref[i],lim),r[i,1:])
    choices = job.commands(u[0],ref[0],lim)
    np.testing.assert_array_equal(choices[4:,:6],np.tile(u[0,:6],(3,1,1)))
    assert np.abs(choices).max()<=.8


def test_actuators_restored_on_error_and_unrelated_joints_untouched():
    model = SimpleNamespace(actuator_gainprm=np.ones((8,4)),actuator_biasprm=np.ones((8,4)),
              actuator_forcerange=np.ones((8,2)),actuator_forcelimited=np.ones(8,bool))
    sim = SimpleNamespace(model=model,axes=np.arange(1,7))
    with pytest.raises(RuntimeError):
        with job.scale(sim,.7):
            np.testing.assert_array_equal(model.actuator_forcerange[1:6],.7)
            np.testing.assert_array_equal(model.actuator_gainprm[[0,6,7]],1.)
            raise RuntimeError
    for v in vars(model).values():
        assert np.all(v==1)


def test_future_readings_and_hidden_outcomes_cannot_change_observer():
    rng = np.random.default_rng(235)
    limit = np.tile(np.array([.06,-1.,1.])[:,None],(1,5))
    d = dict(index=np.arange(8),ref=np.zeros((8,5)),q=rng.normal(size=(8,4,7,13,5)),
             u=rng.normal(size=(8,7,46,5)),outcome=rng.integers(2,size=(8,4,7,3)))
    models = observer.practice(rng.normal(size=(5,2,12,5)),rng.normal(size=(5,12,5)))
    choice,cost = first.classify(models,d,limit)
    d['q'][:,:,1:] = np.nan
    d['q'][:,:,:,6:] = np.nan
    d['u'][:,1:] = np.nan
    d['u'][:,:,5:] = np.nan
    d['outcome'][:] = 1-d['outcome']
    after,err = first.classify(models,d,limit)
    np.testing.assert_array_equal(after,choice)
    np.testing.assert_array_equal(err,cost)
    assert np.isfinite(cost).all()


def test_causal_results_and_limit():
    a = first.report()
    b = transfer.report()
    assert a['advance'] and b['replication']['advance'] and not b['unseen']['advance']
    for row in (a,b['replication']):
        assert row['totals']['full']-row['totals']['unchanged']==16
        for p in row['panels']:
            assert p['full']['cases'][0]['legal']['lost']==[]
            assert all(p['full']['cases'][k]['legal']['without_best']>0 for k in (1,3))
    assert b['unseen']['totals']['lead1']>b['unseen']['totals']['full']
