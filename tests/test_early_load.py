"""CL1821. Previous attempts can affect a later prediction, never their own forecast."""
import json
from hashlib import sha256
from pathlib import Path
import subprocess

import numpy as np

from scripts.continual import early_load as study


def records():
    return study.response(subprocess.check_output(['git','show',study.HARDWARE]))


def test_temporal_order():
    d = json.loads(study.FIT.read_bytes())
    w = np.asarray(d['calibration']['prior']['gain'])
    trials = records()
    original = study.run(trials,'dated',w)
    trials[11][2][3:5,0] += .35
    changed = study.run(trials,'dated',w)
    for key in ('elbow_carry','pulse_carry','wrist_cold'):
        for i in [0,1]:
            def pred(series):
                return series['traces'][i]['scores'][key]['prediction']
            np.testing.assert_array_equal(pred(original),pred(changed))
        i = 2
        assert not np.array_equal(pred(original),pred(changed))
    for key in ('shoulder_frozen','wrist_frozen'):
        assert np.array_equal(pred(original),pred(changed))


def test_preserve_later_and_limit_transient():
    d = json.loads(study.FIT.read_bytes())
    variants = {k:np.array(x['normalized']) for k,x in d['calibration'].items()}
    a,b = variants['signed'],variants['delay']
    assert a.shape==(3,9) and np.all(a[:,-1]==1)
    np.testing.assert_array_equal(a[:,3:],b[:,3:])
    np.testing.assert_array_equal(a[1:],b[1:])
    np.testing.assert_array_equal(b[0,:3],0.)
    assert a[0,1]==a[0,2]<0.


def test_recover_statistics():
    d = json.loads(study.FIT.read_bytes())
    for p,h in d['pins'].items():
        raw = subprocess.check_output(['git','show',p]) if p==study.HARDWARE else Path(p).read_bytes()
        assert sha256(raw).hexdigest()==h
    for k in ('nominal','dated'):
        for model,v in d[k]['stats'].items():
            z = [r['scores'][model] for r in d[k]['traces']]
            t = np.array([r['observed'] for r in d[k]['traces']],dtype=object)
            a = np.array([np.mean(abs(np.subtract(m['prediction'][3:5],y[3:5]))) for m,y in zip(z,t)])
            np.testing.assert_allclose(a.mean(),v['early'])
            assert len(z)==8 and v['both']==sum(q['both'] for q in z)
