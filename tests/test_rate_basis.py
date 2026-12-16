import numpy as np
from scripts.continual import rate_basis as policy,rate_basis_score as score


def test_basis_changes_yaw_and_preserves_norm():
    x = np.array([-1.,0.,1.])
    model = policy.fit(x,np.column_stack((x,np.ones((3,4)))))
    lo,hi = (policy.change(model,'pan',q,None) for q in (-1.,1.))
    assert lo[0]<0<hi[0]
    np.testing.assert_allclose(np.linalg.norm([lo,hi],axis=1),.02)


def test_basis_controls_and_launch_comparisons():
    assert score.report()==score._read(score.ROOT/'results.json')
