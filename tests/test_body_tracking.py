import json
import gzip
from pathlib import Path

import numpy as np

from scripts.continual import body_tracking as b


def data():
    return json.loads(gzip.decompress(Path('artifacts/cl1851_body_tracking/results.json.gz').read_bytes()))


def test_limits_and_causality():
    a = b.Tracker(np.zeros((2,3,8)),np.zeros((3,8)))
    a.reset((np.zeros((4,3)),np.zeros((4,3))))
    v = np.zeros(3)
    for k in range(40):
        u = a.act(np.zeros(3),np.full(3,8. if k<20 else -8.))
        np.testing.assert_array_equal(a.model.x[:,0],u)
        assert np.max(abs(u-v))<=4 and np.max(abs(a.position))<=34
        v = u


def test_preserve_quiet_intervals_in_reversal_clock():
    import scripts.continual.table_observer  # noqa: F401
    from scripts.continual import body_tracking_score as s
    v = np.zeros((9,1,3))
    v[[0,1,8],0,0] = [4,-4,4]
    assert s.metrics(v)['turns']==[0]
    v[2,0,0] = 4
    assert s.metrics(v)['turns']==[1]


def test_recompute_tracking_and_immutable_inputs():
    d = data()
    assert len(d['rows'])==144
    for r in d['rows']:
        q = np.array(r['q'])
        error = abs(q[1:]-np.array(r['target'])[:,None]).mean((0,2))
        np.testing.assert_allclose(error,r['full'])
        np.testing.assert_array_equal(q,np.floor(np.array(r['actual'])+.5))
        u = np.array(r['u'])
        assert np.max(abs(np.diff(u,axis=0)))<=4
        np.testing.assert_array_equal(u[:,0],u[:,7])
