import numpy as np
from scripts.continual import rate_memory as m


def test_only_played_past_errors_influence_rates():
    keys = np.arange(18,dtype=float)[:,None]
    win = np.arange(18)%2==0
    train,test = np.arange(14),np.arange(14,18)
    loss = np.ones((18,7,5))
    loss[:14,1] = .99
    loss[14:,6] = 0.
    for role in m.ROLES:
        first,pred,last = m.readout(keys,loss,win,train,test,role)
        for j,i in enumerate(test):
            altered = loss.copy()
            altered[i:] = 100.
            comparison = m.readout(keys,altered,win^(np.arange(18)>=i),train,test,role)[1]
            np.testing.assert_array_equal(pred[:j+1],comparison[:j+1])
        if role=='frozen':
            np.testing.assert_array_equal(first,last)
        if role=='reset':
            np.testing.assert_array_equal(pred[0],np.full(5,3))
        if role=='carry':
            np.testing.assert_array_equal(pred[0],np.ones(5))
            np.testing.assert_array_equal(pred[1],np.full(5,6))


def test_integrate_references_and_hypotheses():
    q = np.zeros(5)
    state,ref = m.simulate(q,q,np.ones((2,3,5)),np.stack([q+.05,q-1,q+1]))
    np.testing.assert_allclose(ref[:,-1],.15)
    np.testing.assert_allclose(state[-1,:,0],.03)
    np.testing.assert_allclose(state[-1,:,-1],.15)


def test_signed_effect_score():
    assert m.report()==m.read(m.ROOT/'results.json')
