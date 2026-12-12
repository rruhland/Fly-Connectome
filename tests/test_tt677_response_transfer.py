import numpy as np
from scripts.experimental import tt677_response_transfer as T


def test_fold_never_uses_its_own_lateral_results():
    group = np.repeat([0,1,2],4)
    x = np.tile(np.arange(4.),3)[:,None]
    y = group[:,None].astype(float)
    y[0,0] = np.nan
    err = T.assess(x[:,:0],y,group)
    assert np.isnan(err[0,0])
    np.testing.assert_allclose(err[1:4],1.5**2)
    np.testing.assert_allclose(err[8:],(2.-4./7)**2)
