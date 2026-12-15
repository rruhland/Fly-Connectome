import numpy as np
from scripts.continual.stroke_choices_score import compare, report


def test_upper_bound_separates_early_choices():
    y = np.zeros((3,9),bool)
    y[[0,1,2],[0,1,5]] = True
    z = compare(y,np.zeros(3,int),np.arange(3))
    assert (z['fixed'],z['paired'],z['later'],z['full'])==(1,1,2,3)
    assert z['conflicts']


def test_reproduce_and_verify_opportunities():
    r = report()
    assert r['passed']
    for p in r['panels']:
        for k in ('contact','legal','stable'):
            assert p['all'][k]['full']==p['first'][k]['full']+p['later'][k]['full']
            assert p['all'][k]['full']==p['touch'][k]['full']+p['miss'][k]['full']
