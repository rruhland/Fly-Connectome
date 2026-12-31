"""Causality, sufficient statistics and reproducibility of CL1985."""
import gzip
import json

import numpy as np
import pytest
from scripts.continual import echo_rate as law, echo_rate_score as score


def check():
    with gzip.open(score.OUT) as f:
        return json.load(f)


def test_exact_step_interpolation_and_expiry():
    x=law.cumulative(np.array([-.02,0,.5/30,1/30,6/30,9/30,.401]))
    expected=np.zeros_like(x)
    expected[2,0]=.5
    expected[3,0]=expected[4,5]=1.
    expected[5:,-1]=1.
    np.testing.assert_allclose(x,expected,atol=1.e-14)
    r=law.history(np.array([0.]),np.ones((1,3)),.301,.34)
    assert not r.any()


def test_unacknowledged_and_measured_order():
    m=law.Memory(np.zeros((3,law.WIDTH)))
    m.begin([0]*3,[0]*3,1.)
    with pytest.raises(RuntimeError):
        m.measure([0]*3,1.1)
    with pytest.raises(RuntimeError):
        m.forecast([0]*3,.99,1.1)
    with pytest.raises(ValueError):
        m.forecast([np.nan]*3,1.01,1.1)
    m.forecast([3]*3,1.01,1.03)
    with pytest.raises(RuntimeError):
        m.forecast([0]*3,1.02,1.03)
    with pytest.raises(RuntimeError):
        m.measure([0]*3,1.005)
    with pytest.raises(RuntimeError):
        m.begin([0]*3,[0]*3,1.)
    m.measure([1]*3,1.03)


@pytest.mark.parametrize("auto",[True,False])
def test_rls_agrees_with_batch_on_asynchronous_intervals(auto):
    rng=np.random.default_rng(15)
    prior=rng.normal(size=(3,law.WIDTH))
    m=law.Memory(prior,prior_count=7.,autoregressive=auto)
    rows=[]
    for _ in range(2):
        m.begin([0]*3,[0]*3,0.)
        for k in range(47):
            q=rng.normal(size=3)
            ref=rng.integers(-4,4,3)
            m.forecast(ref,k/30.+.006,(k+1)/30.)
            x,y=m.measure(q,(k+1)/30.+rng.uniform(-.003,.003))
            if not auto:
                assert not x[:,-2:].any()
            rows.append((x,y))
        a,b=map(np.array,zip(*rows,strict=True))
        for i in range(3):
            x,y=a[:,i],b[:,i]
            w=np.linalg.solve(x.T@x+7.*np.eye(law.WIDTH),x.T@y+7.*prior[i])
            np.testing.assert_allclose(m.W[i],w,atol=1.e-11,rtol=0.)


def test_prefix_forecast_has_no_future_feedback():
    n=20
    t=np.arange(n)/30.
    q=np.arange(n*3).reshape(n,3).astype(float)
    u=np.diff(q,axis=0).cumsum(axis=0)
    def run(q):
        return score.stream(law.Memory(np.zeros((3,law.WIDTH))),(t,t[:-1]+.004,q,u))
    before=run(q)
    q[7:]+=147
    after=run(q)
    np.testing.assert_array_equal(before[:7],after[:7])
    assert not np.array_equal(before[7:],after[7:])


def test_fixed_reset_and_carry_separate_between_attempts():
    m0=np.ones((3,law.WIDTH))*.1
    t=np.arange(7)/30.
    tape=t,t[:-1],np.arange(21).reshape(7,3),np.ones((6,3))
    for mode in ("fixed","reset","carry"):
        m=law.Memory(m0,mode=mode)
        a=score.stream(m,tape)
        b=score.stream(m,tape)
        assert np.array_equal(a,b)==(mode!="carry")
        assert np.array_equal(m.W,m0)==(mode=="fixed")


def test_archived_scores_include_all_activations_and_holds():
    out=check()
    assert out["counts"]==dict(table=16489,large=357,small=4524,p32=4524)
    assert out["external"]==score.prior.LOCKS
    for k,r in out["scores"].items():
        assert [r[j]["n"] for j in ("all","held","first","first8","onset")]==[395,150,90,40,18]
        assert sum(map(len,out["predictions"][k]))==395
    v=out["scores"]
    assert v["large_carry"]["first"]["mae"]<v["cold_carry"]["first"]["mae"]<v["large_reset"]["first"]["mae"]
    assert v["table_fixed"]["first"]["mae"]>v["hold"]["first"]["mae"]
    for key in ("large","small","table","cold"):
        assert out["predictions"][key+"_carry"][0]==out["predictions"][key+"_reset"][0]
