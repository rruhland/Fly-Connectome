"""Receipt causality, learning from completed intervals, carry and unit checks."""
from copy import deepcopy
from math import nan
import numpy as np
import pytest
from scripts.continual import body_mirror as law

PRIOR=[[float(i) for i in range(1,10)]]*3


def test_held_reference_retains_action_and_holds_only_once():
    curve=law.Curve(PRIOR)
    run=law.Response(curve,(100,43,51),.8)
    with pytest.raises(ValueError):
        run.predict(1.)
    run.acknowledge((103,43,49),1.)
    np.testing.assert_allclose(run.predict(1.+.5/30),[1.5,0.,-1.])
    with pytest.raises(ValueError):
        run.acknowledge((103,43,49),1.)
    run.feedback((0,2,1),1.+1/30,learn=False)
    run.acknowledge((103,43,49),1.+1/30)
    np.testing.assert_allclose(run.predict(1.+3/30),[9.,0.,-6.])
    np.testing.assert_allclose(run.predict(20.),[27.,0.,-18.])
    assert curve.n==0


def test_split_transients_share_a_steady_gain():
    curve=law.Curve(PRIOR,split=True)
    curve.weights[0][9]=7.
    issues=[(0.,(1.,1.,-1.))]
    assert curve.predict(issues,1./30.)==(7.,1.,-1.)
    issues.append((2.,(-1.,-1.,1.)))
    np.testing.assert_allclose(curve.predict(issues,2.+1./30.),[8.,8.,-8.])
    assert curve.predict(issues,4.)==law.ZERO


@pytest.mark.parametrize("split",[False,True])
def test_every_public_read_refits_the_exact_batch_problem(split):
    rng=np.random.default_rng(610)
    w=rng.normal(size=(3,9))
    curve=law.Curve(w,split=split,strength=18.)
    init=np.array(curve.weights)
    xs,targets=[],[]
    for j in range(50):
        history=[(i/30,rng.normal(size=3)) for i in range(j%11+1)]
        t=(len(history)+.3)/30.
        y=rng.normal(size=3)
        xs.append(curve.features(history,t))
        targets.append(y)
        curve.observe(history,t,y)
        for k in range(3):
            X,Y=np.asarray(xs)[:,k,:],np.asarray(targets)[:,k]
            w=np.linalg.solve(X.T@X+18.*np.eye(curve.width),X.T@Y+18.*init[k])
            np.testing.assert_allclose(curve.weights[k],w,atol=1.e-12,rtol=0.)


def test_a_frozen_drop_does_not_receive_next_feedback():
    curve=law.Curve(PRIOR)
    open_loop=deepcopy(curve)
    observer=law.Response(curve,law.ZERO,0.)
    observer.acknowledge((1.,2.,3.),.001)
    prediction=observer.predict(1/30.)
    for t in [-1.,0.,nan]:
        with pytest.raises(ValueError):
            observer.feedback(law.ZERO,t)
    with pytest.raises(ValueError):
        observer.predict(.0001)
    assert curve.n==0
    observer.feedback(law.ZERO,1/30.)
    assert curve.n==1 and curve.predict(observer.issues,1/30.)!=prediction
    assert open_loop.predict(observer.issues,1/30.)==prediction


def test_variable_lag_control_not_calibrated_on_pending_trial():
    study=law.Delay()
    assert study.estimate(0)==(4,0.)
    queue=[]
    for j in [1.,7.,4.,2.,-1.,4.,-5.,2.,1.,8.,1.,3.,0.]:
        queue.append([j]*3)
        observed=[(queue[-k][0] if len(queue)>=k else 0.)+k for k in (1,3,7)]
        study.observe(queue,observed)
    assert [study.estimate(k) for k in range(3)]==[(1,1.),(3,3.),(7,7.)]


@pytest.mark.parametrize("v",[float("inf"),nan])
def test_invalid_values(v):
    run=law.Response(law.Curve(PRIOR),law.ZERO,1.)
    with pytest.raises(ValueError):
        run.acknowledge((v,0.,0.),1.)
    with pytest.raises(ValueError):
        run.acknowledge(law.ZERO,v)
    with pytest.raises(ValueError):
        run.acknowledge(law.ZERO,.99)
