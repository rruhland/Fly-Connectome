from io import StringIO
import json
import numpy as np
import pytest
from scripts.continual import opening_replay as tool

HEADER = ('id,read_ms,cmd_shoulder_deg,cmd_elbow_deg,cmd_wrist_deg,'
          'enc_shoulder_deg,enc_elbow_deg,enc_wrist_deg\n')


def trial(k):
    return ''.join(f'{k},{33*i},{-k*i/8},0,0,{-i/16},0,0\n' for i in range(8))


def test_prior_command_only():
    tape = list(tool.arm.logs.read(StringIO(HEADER+trial(1))))[0][1]
    m = tool.Memory()
    u = np.asarray([v for t,v,q in tape[:5]])
    for j in range(1,5):
        noisy = u.copy()
        noisy[j:] = 15.
        for k,values in m.predict(noisy).items():
            np.testing.assert_array_equal(values[:j],m.predict(u)[k][:j])
    other = [(t,v,q if not i else (1.,2.,3.)) for i,(t,v,q) in enumerate(tape)]
    a,b = m.follow('one',tape),tool.Memory().follow('two',other)
    assert a['actual']!=b['actual'] and a['adapted']==b['adapted']


def test_resume_previous_motion(tmp_path):
    from scripts.continual import offline_ready
    (tmp_path/'readings.csv').write_text(HEADER+trial(1))
    prior = tmp_path/'earlier.json'
    offline_ready.review(tmp_path,save=prior)
    saved = json.loads(prior.read_text())
    later = tool.review(StringIO(HEADER+trial(2)),saved)
    both = tool.review(StringIO(HEADER+trial(1)+trial(2)))
    assert later['prior']==1
    assert later['rows'][0]['adapted']==both['rows'][1]['adapted']
    assert later['rows'][0]['similar']==later['rows'][0]['initial']
    with pytest.raises(ValueError,match='Repeated'):
        tool.review(StringIO(HEADER+trial(1)),saved)
    with pytest.raises(ValueError):
        tool.review(StringIO(HEADER+trial(2)),dict(version='so101-offline-replay-v1',arm=None))


def test_conditional_opening_matches_independent_accumulation():
    rng = np.random.default_rng(6)
    w = rng.normal(size=(3,8))
    u = rng.normal(size=(5,3))
    du = np.diff(u,prepend=np.zeros((1,3)),axis=0)
    dq = [np.sum(w[:,:i+1]*du[i::-1].T,axis=1) for i in range(5)]
    np.testing.assert_allclose(tool.trajectory(u,w),np.cumsum(dq,axis=0),atol=1.e-12)
