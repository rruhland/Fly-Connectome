import numpy as np
from scripts.continual import steering as p,steering_score as s


def test_steer_and_bend_disjoint():
    own = np.arange(1.,12.)
    v = p.swaps(own,-own)
    np.testing.assert_array_equal(v[0],own)
    np.testing.assert_array_equal(v[3,:5],-v[4,:5])
    np.testing.assert_array_equal(v[3,[0,4]],own[[0,4]])
    assert np.all(v[1:,5:10]==-own[5:10]) and not v[1:,10].any()


def test_recovery_counts_shared_wins():
    r = s.report()
    assert r==s._read(p.ROOT/'results.json')
    assert not any(r['decision'].values())
    assert r['stable']['regained']==[30,30,0,3,8,0,2]
    assert r['stable']['count'][3]==6
