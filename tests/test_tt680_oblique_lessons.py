import numpy as np
from scripts.experimental import tt680_oblique_lessons as T


def test_feedback_drive_reconstructs_signed_motion_only_with_matching_body():
    rng = np.random.default_rng(680)
    gain = rng.normal(size=(5,15))
    h = [dict(q=rng.normal(size=6),ref=rng.normal(size=6)) for _ in range(34)]
    row = dict(history=h,actions=rng.uniform(-.8,.8,size=(10,6)))
    y = T.replay_drive(row,gain).reshape(10,5)
    for j,d in enumerate(y,24):
        s = T.T.B.body(h[j]["q"],h[j-1]["q"],h[j]["ref"])
        np.testing.assert_allclose(d-gain@s,row["actions"][j-24,:5],atol=1.e-12)


def test_shared_finalists_are_indexed_by_global_candidate():
    v = np.arange(3*4*3).reshape(3,4,3)
    r = dict(chosen=dict(mixed=28,prior=10),final=[0,10,16,28],grades=v.tolist())
    np.testing.assert_array_equal(T.grades(r,"mixed"),v[:,3])
    np.testing.assert_array_equal(T.grades(r,"prior"),v[:,1])
    np.testing.assert_array_equal(T.grades(r,"base"),v[:,0])
