import numpy as np
from scripts.continual import margin_score as s


def test_choose_uses_only_endpoint_and_nominal():
    i = np.array([1,1,1,2,2,3])
    radius = np.array([4,2,1,2,1,3])
    ok = np.array([1,1,0,0,0,1],bool)
    assert s.choose(i,radius,ok).tolist()==[[0,2,0,1],[3,4,3,4],[5,5,5,5]]


def test_held_inner_heights_and_no_missing_sources():
    d = s.report()
    assert d==s._read(s.ROOT/'results.json')
    assert d['central'] and not d['combined']
    assert d['trials']==9*(118+325)
    for panel in ('cl034','cl035'):
        g = d[panel]
        for role,score in g['scores'].items():
            assert score['all_nine']<=min(g['possible'],score['six'],score['endpoint'])
        assert g['scores']['central']['all_nine']-g['scores']['first']['all_nine']==7
