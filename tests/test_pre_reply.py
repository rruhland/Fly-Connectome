import numpy as np
import pytest
from scripts.continual import pre_reply_score as s


def test_receipt_is_after_credit_and_before_contact():
    p = dict(credit=[dict(t=18,legal=True)],windows=[dict(outgoing=[[j] for j in range(5)])],
             placements={'delivered':[{},dict(far_contact={'time':.34})]})
    assert s.job.record.schedule(p,1)==(4,19)
    p['credit'][0]['t'] = 20
    with pytest.raises(AssertionError):
        s.job.record.schedule(p,1)


def test_common_has_no_flight_argument():
    lim = np.array([[.1]*6,[-1.]*6,[2.]*6])
    np.testing.assert_array_equal(s.job.shared(lim),[2]*5)
    np.testing.assert_array_equal(s.job.shared(lim,True),[-1,2,2,-1,2])


def test_pre_reply_records():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    for r in d['results'].values():
        assert r['valid']+sum(r['rejected'].values())==57
        assert set(r['stable'])<=set(r['won'])<=set(r['hit'])
