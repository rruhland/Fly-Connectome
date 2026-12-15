import numpy as np
from scripts.continual import reach_audit_score as s


def test_nearest_interior_and_endpoints():
    path = np.array([[0.,0.,0.],[1.,0.,0.],[1.,2.,0.]])
    assert s.closest([.5,.1,0.],path)==.1
    assert s.closest([1.,3.,0.],path)==1.
    assert s.closest([-1.,0.,0.],path)==1.


def test_replay_and_certificate_records():
    d = s._read(s.ROOT/'results.json')
    assert all(s.digest(k)==h for k,h in d['pins'].items())
    assert len(d['rows'])==45 and s.summary(d['rows'])==d['stats']['all']
    assert all(row['stock_point']<=s.BOUND<row['stand_point'] for row in d['rows'])
    assert d['stats']['deep']['stand_nearest']['paid_outside']==10
    assert d['stats']['shallow']['legal']==11
    for i in range(2):
        for j in range(4):
            for f,n,p,w,v in s.job.records(i,j,set()):
                assert f['index'][n,-1]==-s.job.LEAD
                assert len(w['pre'])>s.job.LEAD
