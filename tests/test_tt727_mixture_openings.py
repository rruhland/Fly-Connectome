import numpy as np
from scripts.experimental import tt727_mixture_openings as T


def test_stored_shift_follows_rehearsal_exactly():
    p = T.check()
    data = T.L.check()
    y = np.stack([r['grades'] for k in T.T.PANELS for r in data[k]])
    _, _, b, _ = T.L.course(y[:, :, 1])
    np.testing.assert_array_equal(b, p['shift'])
    assert np.abs(b).max() <= .16


def test_count_direct_physical_gains_and_losses_separately():
    def row(s, a, b):
        return dict(stock=s, results=[dict(legal=a), dict(legal=b)])
    z = T.stats([row(0, 1, 0), row(1, 0, 1), row(0, 0, 1)])
    assert z == dict(n=3, legal=[1, 1, 2], saves=2, lost=1)
