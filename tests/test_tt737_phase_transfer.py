import numpy as np
from scripts.experimental import tt737_phase_transfer as T


def test_transfer_does_not_share_incoming_balls_with_practice():
    a,b = [T._read(root/'summary.json') for root in (T.P.ROOT,T.ROOT)]
    assert set(a['arrivals']).isdisjoint(b['arrivals'])
    assert len(b['arrivals'])==len(b['grades'])==344
    s = b['stats']
    np.testing.assert_array_equal(np.array(b['grades'])[:,:,1].sum(0),s['legal'])
