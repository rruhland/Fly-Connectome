import numpy as np
from scripts.continual import low_face as h, low_face_score as s


def test_joint_and_landing_constraints():
    a,b = h.constraint('interior'),h.constraint('full')
    assert len(h.constraint('geometry'))==7 and a.shape==b.shape==(13,)
    assert (a>=b).all() and (a>b).sum()==4


def test_native_edge_recheck_and_controls():
    r = s.report()
    assert r==h._read(h.ROOT/'results.json')
    assert not r['criterion']['edge'] and not r['criterion']['advance']
    assert r['groups']['below']['edge']['totals']==dict(n=18,hit=18,forward=16,legal=0,robust=0)
    assert r['groups']['below']['either']['covered']['robust']==[19]
    for item in r['cases']:
        if item['case']==7:
            assert 65<item['minima']['interior']<76
            assert item['minima']['full']<65
