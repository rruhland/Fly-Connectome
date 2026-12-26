import gzip
import json

import numpy as np

from scripts.continual import shared_lag_play as job


def test_common_and_private_components():
    e = dict(x=np.zeros((2,35)))
    d = np.ones((2,2,5))
    f = np.array([[1.,1.,1.],[.5,-.5,0.]])
    full,common,local,reverse = (job.study.inputs(e,d,f,k)[:,:,2::11]
            for k in ('carry','common','local','reverse'))
    np.testing.assert_allclose(full,common+local)
    np.testing.assert_allclose(reverse,local-common)
    assert np.all(common[1]==0.) and np.all(local[0]==0.)
    np.testing.assert_array_equal(f,[[1.,1.,1.],[.5,-.5,0.]])


def test_delays_keep_position():
    p = np.arange(142,dtype=float)
    out = job.study.shifted(p,1.5)
    np.testing.assert_array_equal(out[39:58:9],p[39:58:9])
    assert out[31]==0 and out[32]==.5*p[31]
    np.testing.assert_array_equal(job.study.shifted(p,0.),p)


def test_previous_motion_cannot_change_first_release():
    d = json.loads(gzip.decompress((job.ROOT/'results.json.gz').read_bytes()))
    assert len(d['rows'])==240
    for r in d['rows']:
        if not r['offer']:
            assert not np.any(r['change'])
            for m,tape in zip(job.MODES,r['tape'],strict=True):
                if m!='fixed':
                    assert tape==r['tape'][0]
    assert job.summary(d['rows'])==d['stats']['all']
