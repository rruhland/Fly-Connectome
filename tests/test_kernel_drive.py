import numpy as np

from scripts.continual import kernel_drive as m


def test_equal_body_estimates_preserve_the_original_motion():
    start = np.arange(600.)
    x = np.ones((4,35))
    out = m.values(x,np.ones((4,5)),m.difference(start,start),np.ones((2,*m.SHAPE)))
    np.testing.assert_array_equal(out,np.stack((x,x)))


def test_rate_only_changes_before_existing_joint_limits():
    frames = [dict(choice=dict(originalH=h)) for h in (11,4,1,-2,-4)]
    b = m.basis(frames)
    assert np.all(b.sum(1)<=1.+1.e-12)
    out = m.values(np.zeros((5,35)),b,np.ones((3,4)),np.full((1,*m.SHAPE),20.))
    np.testing.assert_allclose(out[0,:,2::11],8.)
    assert np.count_nonzero(out)==15


def test_fitted_scores_and_control_variants():
    # Load the earlier study separately to limit nested pytest imports.
    import scripts.continual.table_observer  # noqa: F401
    from scripts.continual import kernel_drive_score as s
    w = s.retrieve_weights()
    assert w.shape==(2,*m.SHAPE) and not w[1,:,:,1:].any()
    d = s.pair.read(s.ROOT/'results.json.gz')
    for k,(_,width) in s.SIZE.items():
        q = d['panels'][k]
        results = s.summarize(q['rows'],width)
        for mode in s.ROLES:
            np.testing.assert_array_equal(results[mode]['slot'],q['plays'][mode]['slot'])
        assert results['association']['slot'][0]==results['ready']['slot'][0]
    assert not d['advance']
