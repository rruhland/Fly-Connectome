import json
import numpy as np
from scripts.continual import swing_join as swing


def test_bounded_splice_keeps_prefix_tail_and_total():
    rng = np.random.default_rng(1107)
    for end in range(8,15):
        for _ in range(8):
            u = np.clip(rng.normal(0.,.9,(46,5)),-.8,.8)
            u[:,0] = .8
            v = swing.smooth(u,end)
            np.testing.assert_array_equal(u[:4],v[:4])
            np.testing.assert_array_equal(u[end:],v[end:])
            np.testing.assert_allclose(u.sum(0),v.sum(0),atol=1.e-10)
            assert np.max(abs(v))<=.8
            assert np.linalg.norm(np.diff(v,2,axis=0))<=np.linalg.norm(np.diff(u,2,axis=0))+1.e-10


def test_smoothing_isolated_from_forecast():
    stats = json.loads((swing.source.ROOT/'results.json').read_text())['stats']
    a,b = stats['immediate'],stats['smooth']
    assert a['changed']==b['changed']==115
    for k in ('nominal','stable'):
        assert a[k]==b[k]
    assert b['command']<a['command'] and b['measured']<a['measured']
