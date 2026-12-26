from hashlib import sha256
import gzip
import json
import numpy as np
from scripts.continual import arm_tolerance as study


def test_desk_calibration_resamples_whole_prior_episodes():
    q = json.loads(gzip.decompress((study.ROOT/'results.json.gz').read_bytes()))
    weights,samples,coverage,digest = study.responses()
    assert np.all(samples<10) and samples.shape==(64,10)
    np.testing.assert_allclose(weights,q['weights'])
    assert digest==sha256(study.ref.arm.logs.recorded().encode()).hexdigest()
    assert coverage==q['coverage'] and coverage['all']['n']==591
    assert study.summary(q['rows'])==q['stats']
    assert len(q['rows'])==52 and max(r['measured'] for r in q['rows'])<1.e-8


def test_physical_ready_pose_and_all_increments_unchanged():
    x = np.arange(142,dtype=float)+1.
    u = np.arange(60,dtype=float).reshape(-1,5)
    w = np.arange(27,dtype=float).reshape(3,9)+2.
    y,v = study.change(x,u,w,-1)
    np.testing.assert_allclose(x[111:114]*x[39:58:9],y[111:114]*w[:,-1])
    np.testing.assert_allclose(u-x[110:115],v-y[110:115])
    np.testing.assert_allclose(np.diff(u,axis=0),np.diff(v,axis=0))
    assert y[106]==-1
