import numpy as np
from scripts.experimental import tt669_terminal_feedback as T


def test_early_feedback_reproduces_exact_ten_teacher_commands():
    rng = np.random.default_rng(669)
    stride = np.arange(1,7)*.02
    u = rng.uniform(-.8,.8,(10,6))
    refs = np.cumsum(np.vstack([np.zeros(6),u*stride]),axis=0)
    prev = np.zeros(6)
    h = [dict(q=rng.normal(size=6),ref=r) for r in refs]
    k = rng.normal(size=(10,5,15))
    y = T.early(h,prev,stride,k).reshape(10,5)
    for i,v in enumerate(h[:10]):
        drive = y[i]-k[i]@T.B.body(v["q"],prev,v["ref"])
        np.testing.assert_allclose(drive,u[i,:5],atol=1.e-12)
        prev = v["q"]


def test_remote_sights_have_no_effect():
    x = np.zeros((4,6))
    delta = np.ones((4,25))
    np.testing.assert_allclose(T.residual(x,delta,np.zeros(6)),2./3)
    np.testing.assert_allclose(T.residual(x,delta,np.full(6,30)),0.)
