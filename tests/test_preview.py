import numpy as np
from scripts.continual import preview as p, preview_score as s


def test_delayed_packet_cannot_change_public_approach():
    x = np.array([.1,.1,1.3,0.,-4.,-1.])
    pre = [dict(x=None),dict(x=x,ref=np.zeros(5)),dict(x=x,ref=np.zeros(5))]
    limits = np.array([[.1]*5,[-2.]*5,[2.]*5])
    def issue(actual):
        memory = p.Correction()
        u,h = p.prepare(pre,np.zeros((3,5)),limits,memory,lambda z:(True,z[:5]),actual)
        assert memory.count==1 and h['count']==0 and h['lead']==2
        return u,memory.predict(x,h['raw'])
    v,a = issue(x)
    w,b = issue(-x)
    np.testing.assert_array_equal(v[:-1],w[:-1])
    assert not np.array_equal(v[-1],w[-1]) and not np.array_equal(a,b)


def test_recount_projection_and_retention():
    out = s.report()
    assert out==p._read(p.ROOT/'results.json')
    assert not out['allowed'] and not out['online'] and not out['future']
    assert out['stats']['all']['all_nine']['total']==[17,22,22,23,22]
    assert out['stats']['all']['legal']['loss'][3]==[8,11]
