import numpy as np
from scripts.continual import recovery_teacher_score as result
from scripts.continual import recovery_teacher as job


def test_target_and_saturation():
    limits = np.tile([.08,-1.,1.],(5,1)).T
    q = np.full(5,.15)
    v = np.full(5,.03)
    ref = np.full(5,-.8)
    for remaining in range(30,-1,-1):
        cmd,ref = job.command(q,v,remaining,ref,limits)
        assert np.max(abs(cmd))<=.8
        if remaining<=7:
            np.testing.assert_allclose(ref,q+np.clip(3-remaining,-3,1)*v)


def test_recovery_event_audit():
    d = job._read(job.ROOT/'results.json')
    assert result.score()==d
    assert all(job.digest(k)==v for k,v in d['pins'].items())
    assert d['scores']['original']['paid']==3
    assert all(v['saved']-v['lost']==v['all_low']-4 for v in d['scores'].values())
    assert d['scores']['early']['departure']['n']==d['scores']['early']['contacts']
