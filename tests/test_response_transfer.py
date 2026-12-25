import numpy as np
from scripts.continual import response_transfer as run,response_transfer_score as study


def test_local_tracking_error_cancels_and_unexplained_motion_survives():
    rng = np.random.default_rng(1030)
    ref = rng.normal(size=(48,3))
    x = run.features(ref)
    a,b = rng.normal(size=(2,run.LAGS))
    q = ref+x@b
    np.testing.assert_allclose(run.fit([(q,ref)]),b)
    noise = rng.normal(size=q.shape)
    out = run.change(q+noise,ref,a,b,'transport')
    np.testing.assert_allclose(out,ref+x@a+noise)
    np.testing.assert_allclose(run.change(q+noise,ref,b,b,'transport'),q+noise)
    np.testing.assert_array_equal(run.features(ref[:19]),x[:19])


def test_moments_use_only_pitch_and_never_cross_a_drop():
    a = list(run.desk(set()))
    assert len(a)==40
    entries = list(run.samples(a,np.ones(5)))
    for _,n,r,state,u in entries:
        assert n==75 and not np.any(u[:,[0,4]]) and not np.any(state[:,:,[0,4]])
        assert not np.any(state[0,1:])
        np.testing.assert_allclose(r[1:]-r[:-1],u[:-1])
    d = run.worker._read(run.ROOT/'results.json')
    assert study.grade(d['stats'],d['diffs'])==d['checks']
    assert {i['n'] for i in d['info'].values()}=={sum(3*(75-h)*40 for h in range(1,46))}
