from unittest.mock import patch
import numpy as np
from scripts.continual import live_windup as job,live_windup_score as s


def test_one_trigger_latches_without_reusing_a_future_frame():
    limits = np.array([[.1]*5,[-2.]*5,[2.]*5])
    raw = np.array([.5,-.3,.2,-.01,.02])
    ref = np.zeros(5)
    stay = np.zeros(6)
    policy = job.Preparation('immediate',None,None)
    cue = np.array([0.,0.,1.,0.,-4.,0.])
    def call(x):
        return policy.issue(x,ref,limits,0.,stay)
    with patch.object(job.early,'windup',return_value=raw) as read:
        assert call(None) is stay
        assert call(-cue) is stay
        expected = np.array([.8,-.8,.8,-.1,.2,0])
        np.testing.assert_allclose(call(cue),expected)
        np.testing.assert_allclose(call(None),expected)
        np.testing.assert_allclose(call(cue),expected)
        assert read.call_count==1


def test_native_counts_and_criteria():
    d = job._read(job.ROOT/'results.json')
    assert s.report()==d
    assert d['criteria']==dict(passed=False,gained=2,lost=1,deep_lost=1,positive=1)
    assert d['panels']['immediate']['replies']==[17,17]
    assert sum(v['lead'] for v in d['cues']['immediate'])==169
