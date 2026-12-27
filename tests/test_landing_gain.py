import gzip
import json
from pathlib import Path

import numpy as np

from scripts.continual import landing_gain as study


def read(p):
    return json.loads(gzip.decompress(p.read_bytes()))


def test_drift_is_only_available_at_rise_and_uses_distinct_times():
    def point(y,t,v):
        return dict(y=y,t=t,vz=v)
    fs = [dict(obs=dict(samples=row)) for row in
          [[point(0.,0.,-1.)],[None],[point(.003,.03,.7)],[point(-.01,.06,1.)]]]
    np.testing.assert_allclose(study.projection(fs),[0.,0.,.028/.065,.028/.065])
    assert np.array_equal(study.projection(fs[:2]),np.zeros(2))


def test_no_correction_and_sensor_removal():
    x = np.ones((8,35))
    b = np.ones((8,4))*.25
    w = np.zeros((1,*study.SHAPE))
    w[:,:,:,2] = 4
    e = dict(origin=np.array([4,5,6]))
    assert np.array_equal(study.apply(e,x,b,np.ones(8),w,0.),x[None])
    a = study.apply(e,x,b,np.ones(8),w,-1.)
    np.testing.assert_array_equal(a[:,:,2::11],-3.)
    np.testing.assert_array_equal(a[:,:,:2],x[None,:,:2])


def test_closed_screen_preserves_baselines_and_boundaries():
    d = read(study.ROOT/'results.json.gz')
    assert study.src.pins(list(map(Path,d['pins']))) == d['pins']
    assert len(d['rows'])==88
    base = read(study.common.ROOT/'results.json.gz')['rows'][72:]
    for r,o in zip(d['rows'],base,strict=True):
        assert r['pitch'][0]==o['pitch'][0]
        assert r['pitch'][7]==o['pitch'][2]
        for i in (1,2):
            for k in (2,4):
                assert r['pitch'][i][:r['onset']]==r['pitch'][i+k][:r['onset']]
    assert d['stats']['all']['hits'][:3]==[107,115,118]
    assert d['stats']['all']['lost'][:3]==[0,1,0]
