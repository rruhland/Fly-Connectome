import numpy as np
from scripts.continual import grip_goals_score as s


def test_conflict_needs_two_disjoint_winners():
    hit = np.array([[[1,0],[1,1],[0,0]],[[0,1],[1,0],[0,1]]],bool)
    assert s.conflict(hit)==dict(separate=5,shared=4,cases=[0])


def test_recount():
    out = s.report()
    assert out==s._read(s.ROOT/'results.json')
    assert out['advance']==[1,3] and not out['invalid']
    assert out['calls']==5690
    for v in out['panels'].values():
        for r in v['agreement']:
            assert r['shifted']['preserved']>r['original']['preserved']
