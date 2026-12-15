import numpy as np
from scripts.continual import face_entry as s,face_entry_score as score


def test_interpolate_but_never_bridge_missing_packet():
    gap = np.array([[.04,.06,0],[.04,-.06,0]])
    normal = np.tile([0.,1.,0.],(2,1))
    for t,n in [([1,3],8),([1,2],1)]:
        assert np.isnan(s.entry(np.array(t),gap,normal,n)).all()
    t,r = s.entry(np.array([1,2]),gap,normal,8)
    assert 1<t<2 and abs(r-.04)<1.e-10


def test_contact_grade_includes_misses():
    d = score.report()
    assert d==s._read(s.ROOT/'results.json') and d['advance']
    a = d['groups']['all']
    assert a['hits']==28 and a['misses']==13
    assert a['methods']['entry']['n']==26 and not a['methods']['entry']['false']
    assert d['groups']['fault']['methods']['entry']['physical']['median']>8
