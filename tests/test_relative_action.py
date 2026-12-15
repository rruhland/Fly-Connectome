import numpy as np
from scripts.continual import relative_action as r


def test_mapping_has_no_built_in_sign_or_context_order():
    rates,weight = r.posterior(np.zeros((3,3,2)))
    np.testing.assert_allclose(weight,1/27)
    np.testing.assert_allclose(rates[:,1],rates[:,2])
    c = np.ones((3,3,2))
    c[:,1,1] = 15
    c[:,2,0] = 15
    assert np.all(r.posterior(c)[0].argmax(1)==1)
    assert np.all(r.posterior(c[:,[0,2,1]])[0].argmax(1)==2)


def test_scheduled_movement_balance():
    for seed in (None,31569001):
        a = r.schedule(seed).reshape(3,29,3)
        np.testing.assert_array_equal(np.sort(a,axis=2),np.broadcast_to(np.arange(3),a.shape))


def test_new_inputs_and_random_assignments():
    d = r.report()
    assert d==r.p._read(r.ROOT/'results.json')
    assert d['criteria']['advance']
    assert len(d['randomized'])==24
    main = d['original']['87']['shared']
    assert main['later']['stable']==82 and main['rapid']['stable']==31
    for k in ('later','rapid'):
        for ctrl in ('wins','mistakes'):
            assert d['mean']['30']['shared'][k]['stable']>d['mean']['30'][ctrl][k]['stable']
