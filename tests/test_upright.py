import numpy as np
from scripts.continual import upright_score as s


def test_distinct_shoulder_at_same_inclination():
    f = [0.,1.33,.35]
    a,v,t = s.job.pose(f,True,False)
    b,u,r = s.job.pose(f,False,True)
    np.testing.assert_allclose(a[1:4].sum(),b[1:4].sum())
    assert a[1]>b[1] and a[2]<b[2] and t==r and v.any() and not u.any()
    assert s.active(f) and not s.active([.17,1.33,.35])


def test_upright_reissue():
    out = s.report()
    assert out==s._read(s.ROOT/'results.json')
    assert not out['advance']
    d,_,_,_ = s.load()
    # Shoulder and split must prepare independently of the future onset values.
    assert d['start_pad'].sum()==1 and len(d['index'])==103
    for p in out['panels']:
        assert set(p['active'])<=set(p['early'])
        assert p['roles']['stock']['changed']==0
        for r in p['roles'].values():
            for k in ('hit','legal','stable'):
                score,gain,loss = r[k]
                assert score==p['roles']['stock'][k][0]+gain-loss


def test_early_controls_independent_of_future():
    j = s.job
    history = [dict(x=[0.,.05,1.3,0.,-3.,0.],ref=np.zeros(5)) for _ in range(14)]
    limits = np.array([[.08]*5,[-2.]*5,[2.]*5])
    def prepare(x):
        return j.prefix(history,np.zeros((14,5)),limits,lambda _:[.05,1.35,.4],x)[0]
    left,right = prepare([-.10,1.4,.3]),prepare([.3,.9,.3])
    np.testing.assert_array_equal(left[:9],right[:9])
    assert not np.array_equal(left[9:],right[9:])
