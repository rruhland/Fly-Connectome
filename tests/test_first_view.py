import numpy as np
from scripts.continual import first_view_score as s


def test_circular_and_clipped():
    y,x = np.ogrid[:288,:384]
    m = (x-191.5)**2+(y-143.5)**2<20**2
    assert abs(s.aspect(m))<1.e-12
    m[0,0] = True
    assert np.isnan(s.aspect(m))


def test_precontact_only():
    r = s.report()
    assert r==s._read(s.ROOT/'results.json')
    assert r['valid']==15 and r['advance'] is None
    assert r['roles']['area']==r['roles']['pooled']==r['roles']['aspect']
    assert r['roles']['raw']['correct']==7
