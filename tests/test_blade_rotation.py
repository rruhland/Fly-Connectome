import numpy as np
from scripts.continual import rotation_score as s


def test_all_settings_matched():
    y = np.tile(np.eye(3,dtype=bool),(4,1,1))
    d = s.compare(y)
    assert d['gain']==8 and d['constant']==[4,4,4]
    assert d['matched']==12 and d['wrong']==4
    assert d['added']==[0,4,4] and d['lost']==[0,0,0]


def test_unchanged_motion_is_best():
    y = np.zeros((4,3,3),bool)
    y[:,:,0] = True
    r = s.compare(y)
    assert r['gain']==-8 and r['lost']==[0,4,4]


def test_archived_rotation():
    out = s.report()
    assert out==s._read(s.ROOT/'results.json')
    main = out['scores']['main']
    assert main['legal']['counts'][0][0]==84
    assert main['paired']['counts'][0][0]==69
