import json
import subprocess
import numpy as np
from scripts.continual import gripper_reference as study


def test_body_model_ready_and_set_partition():
    dump="console.log(JSON.stringify(require('./scripts/continual/delayed_contacts.cjs').ready))"
    q=json.loads(subprocess.check_output(['node','-e',dump],text=True))
    np.testing.assert_allclose(study.READY,q,rtol=0,atol=1e-12)
    assert study.SOURCE.exists()
    d=json.loads((study.ROOT/'results.json').read_text())
    for k,rows in d['rows'].items():
        assert study.grade(rows)==d['scores'][k]
        for v in rows:
            assert not 829001<=v['seed']<=829128
            if v['used']:
                est=study.predict(d['model'],(v['raw'],np.array(v['features'])))
                assert abs(est-v['estimate'])<1.e-10
            else:
                assert v['estimate']==0.
    assert d['scores']['new']['passed'] and d['scores']['nominal']['passed']
    assert not d['scores']['shifted']['passed'] and d['scores']['blocked']['used']==0


def test_arm_only_calibration_fit():
    rng=np.random.default_rng(829)
    X=rng.normal(size=(40,10))
    pitch=rng.normal(size=40)
    y=pitch+X@rng.normal(size=10)
    model=study.fit(list(zip(zip(y,X),pitch)))
    Z=(X-X.mean(0))/X.std(0)
    coef=np.linalg.lstsq(np.vstack([Z,np.eye(10)]),np.r_[y-pitch,np.zeros(10)],rcond=None)[0]
    np.testing.assert_allclose(model['weights'],coef/X.std(0),atol=1.e-10)
    assert study.predict(model,(None,None))==0.
