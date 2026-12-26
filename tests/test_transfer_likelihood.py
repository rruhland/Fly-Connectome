"""Prediction can only depend on commands and measured transitions so far."""
import numpy as np
import pytest

from scripts.continual import transfer_likelihood as law, learned_transfer as fit


def tape(s=1.):
    u = np.array([[.1,.2,.3],[.2,.1,-.4],[.4,-.2,0.],[.1,.1,.1],[0.,0.,0.]])*s
    return list(zip(u,np.vstack([np.zeros(3),u[:-1]*.8]),strict=True))


def test_trace_reads_one_step_before_writing():
    a = law.Trace()
    u,q = tape()[0]
    x = a.tick(u,q)
    assert not a.count and not a.writes and not a.stats.any()
    a.tick(*tape()[1])
    assert a.count==a.writes==1
    np.testing.assert_allclose(a.stats,law.gram(x,tape()[1][1]))
    with pytest.raises(ValueError):
        law.Trace().tick(u,u)
    with pytest.raises(ValueError):
        a.tick(u,[np.nan]*3)


def test_cached_weights_against_explicit_integral():
    m = law.Archive(limit=2)
    for value in (1.,-1.,.5,2.):
        m.begin()
        for i,(u,q) in enumerate(tape(value)):
            p = m.tick(u,q)
            t = m.trace
            expected = law.weights(m.history,m.n,t.stats,t.count)
            np.testing.assert_allclose(m.mass,expected)
            if i==0:
                np.testing.assert_array_equal(expected,np.full(len(m.past),.5))
            if not m.past:
                for pred in p.values():
                    np.testing.assert_array_equal(pred,p['reset'])
        m.finish()
    assert len(m.past)==2
    assert np.allclose(m.past[0].u,np.zeros(3))
    assert np.linalg.norm(m.past[0].stats)<np.linalg.norm(m.past[1].stats)


def test_learn_only_after_observation_and_never_across_boundary():
    m = fit.Skill()
    m.memory.limit = 2
    for k in range(4):
        before = m.gram.copy()
        m.begin()
        initial = m.tick(*tape()[0])
        np.testing.assert_array_equal(m.gram,before)
        np.testing.assert_array_equal(initial['learn'],initial['between'])
        if k:
            key,alone,joined = m.pending
            assert key.shape==(min(k,2),24)
            np.testing.assert_allclose(joined,(law.solve(m.memory.history)*m.memory.trace.pending).sum(axis=-1))
            obs = tape()[1][1]
            local = np.abs(obs-alone).mean()
            gain = np.abs(obs-joined).mean(axis=1)
            expected = m.rhs+key.T@((local-gain)/(local+gain+law.COUNT))/len(key)
        for i,(u,q) in enumerate(tape()[1:]):
            result = m.tick(u,q)
            assert np.isfinite(list(result.values())).all()
            if k and i==0:
                np.testing.assert_allclose(m.rhs,expected)
                np.testing.assert_allclose(m.gram,before+key.T@key/len(key))
        m.finish()
        assert len(m.openings)==len(m.memory.past)==min(k+1,2)
