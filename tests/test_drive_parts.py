import numpy as np
from scripts.continual import drive_parts as p,drive_parts_score as s


def test_exchange_disjoint_components():
    own = np.arange(1.,12.)
    other = -own
    v = p.hybrids(own,other)
    for slot in range(8):
        q = v[slot]
        assert np.all(q[:5]==(other if slot&1 else own)[:5])
        assert np.all(q[5:10]==(other if slot&2 else own)[5:10])
        assert q[10]==(other if slot&4 else own)[10]
    assert not v[8,5:10].any() and v[8,10]==own[10]
    np.testing.assert_array_equal(v[9,:10],own[:10])
    assert v[9,10]==0


def test_oracle_diagnosis_and_zero_controls():
    r = s.report()
    assert r==s._read(p.ROOT/'results.json')
    assert [k for k,d in r['decision'].items() if d['acquire']]==['pose']
    assert [k for k,d in r['decision'].items() if d['credit']]==['rate','time']
    assert r['groups']['higher']['stable']==[7,0,7,0,6,0,6,0,1,7]
    assert r['groups']['all']['stable'][6]==21
    assert r['groups']['new_shallow']['stable'][6]==7
