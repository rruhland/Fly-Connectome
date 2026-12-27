import numpy as np
import pytest

from scripts.continual import response_shape_play as m


def test_static_response_is_identity():
    a = np.eye(3,8)
    w = m.design(a,a)
    assert not w.any()
    r = np.arange(24).reshape(8,3)
    np.testing.assert_array_equal(m.shape(r,w),r)


def test_total_unclipped_movement_and_causality():
    rng = np.random.default_rng(8)
    x = np.pad(rng.normal(size=(20,3)),((0,3),(0,0)))
    w = m.design(rng.normal(size=(3,8)),rng.normal(size=(3,8)))
    y = m.shape(x,w)
    np.testing.assert_allclose(y.sum(0),x.sum(0))
    np.testing.assert_array_equal(m.shape(x[:5],w),y[:5])


def test_delayed_goal_calls_for_smoothing():
    a = np.zeros((3,8))
    a[:,0] = 1.
    ref = np.roll(a,1,1)
    w = m.design(ref,a)
    assert np.all(w[:,0]<0.)
    out = m.shape(a.T,w)
    assert np.linalg.norm(out-ref.T)<np.linalg.norm(a-ref)


def test_refuse_incomplete_or_nonfinite():
    with pytest.raises(ValueError):
        m.design(np.zeros((3,8)),np.zeros((3,9)))
    with pytest.raises(ValueError):
        m.design(np.zeros((3,8)),np.full((3,8),np.nan))


def test_archive_limits_and_cost():
    import scripts.continual.table_observer  # noqa: F401
    from scripts.continual import response_shape_play_score as s
    d = s.pair.read(s.ROOT/'results.json.gz')
    for panel in d['panels'].values():
        stats = s.summary(panel['rows'])
        assert stats['match']['n']<stats['ready']['n']
        assert stats['match']['changed_error']['early']<stats['ready']['changed_error']['early']
        for row in panel['rows']:
            for z in row['results'].values():
                assert np.max(abs(np.asarray(z['issued'])))<=34
                assert np.max(abs(np.diff(z['issued'],axis=0)))<=8
