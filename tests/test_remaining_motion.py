"""Counterfactual command holds and direct horizon learning."""
import numpy as np
import pytest

from scripts.continual import remaining_motion as model, remaining_motion_score as score


def test_prior_future_terms():
    impulse = np.arange(1.,9.)[None,:]*np.ones((3,1))
    r = model.Remaining(impulse)
    np.testing.assert_array_equal(r.read([0,0,0]),0.)
    r.write([2,3,4])
    p = r.read([2,3,4],False)
    np.testing.assert_array_equal(p,np.outer([2,5,9],[2,3,4]))
    r.write([1,7,4])
    p = r.read([0,0,0],False)
    np.testing.assert_array_equal(p,np.outer([3,7,12],[2,3,4])+np.outer([2,5,9],[-1,4,0]))


def test_projection_and_updates():
    # A purely instantaneous actuator has no residual change in a hold,
    # even when the following training requests all move.
    impulse = np.zeros((3,8))
    impulse[:,0] = 1
    r = model.Remaining(impulse)
    rng = np.random.default_rng(171200)
    q = np.zeros(3)
    for u in rng.normal(size=(20,3)):
        np.testing.assert_allclose(r.read(q),0.,atol=1.e-12,rtol=0)
        r.write(u)
        q = u


def test_boundaries_and_pending():
    r = model.Remaining(np.zeros(24))
    with pytest.raises(ValueError):
        r.write([0,0,0])
    with pytest.raises(ValueError):
        r.read([np.nan,0,0])
    r.read([0,0,0])
    with pytest.raises(ValueError):
        r.read([0,0,0])
    r.write([1,0,0])
    r.reset()
    np.testing.assert_array_equal(r.read([10,20,30]),0.)
    assert not r.pending


def test_three_unchanged_commands():
    samples = [(i,(float(i>=5),0.,0.),(i*.1,0.,0.)) for i in range(10)]
    results = score.trials([('one',samples)],0)
    assert [r['i'] for r in results]==[1,2,6]
    np.testing.assert_allclose([r['peak'] for r in results],.3)
    changed = list(samples)
    changed[4] = (4,(0.,0.,0.),(42.,0.,0.))
    later = score.trials([('one',changed)],0)
    assert later[0]['peak']>40 and later[0]['pred']==results[0]['pred']
