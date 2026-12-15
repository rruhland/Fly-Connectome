import numpy as np
from scripts.continual import event_transfer_score as compact, visible_events as extended, event_shuffle
from scripts.continual.event_transfer import Teacher, patches, locate


def test_positions_excluded_and_empty_map_abstains():
    e = np.zeros((65,100),np.int8)
    e[26:29,23:26] = 1
    e[26:29,26:29] = -1
    e[26,67] = 1
    xy, features, simple = patches(e)
    x2, f2, _ = patches(np.roll(e,5,axis=0))
    np.testing.assert_array_equal(xy+[0,5],x2)
    np.testing.assert_array_equal(features,f2)
    teacher = Teacher()
    teacher.observe(xy,features,np.array([25,27]))
    assert teacher.n==1
    bank = dict(three=teacher.read())
    assert locate((xy,features,simple),bank)['three'][0]<30
    assert not any(locate(patches(e*0),bank).values())


def test_both_camera_recounts():
    for method in (compact,extended):
        r = method.report()
        saved = compact._read(method.ROOT/'results.json')
        assert not r['passed']
        assert r['panels']==saved['panels'] and r['updates']==saved['updates']
    s = event_shuffle.report()
    assert s['panels']==compact._read(extended.ROOT/'shuffle.json')['panels']
