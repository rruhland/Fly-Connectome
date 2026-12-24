import json
import numpy as np
from scripts.continual import matched_rebound as study


def test_identical_windows_no_false_motion():
    q=np.zeros((7,5))
    still=study.score(q)
    assert still['rate'] is None and still['path_deg']==0.
    q[:,1]=[0,.2,.4,.4,.4,.2,0.]
    r=study.score(q)
    assert r['turns']==[0,1,0,0,0]
    assert abs(r['rate']-7.5)<1.e-10 and abs(r['seconds']-.2)<1.e-10
    d=study.difference({0:r,1:r},{0:still,1:r})
    assert d['rate']['n']==1 and d['reversals']['higher']==1


def test_coverage_and_replay():
    d=json.loads((study.ROOT/'results.json').read_text())
    assert len(d['rows'])==54
    assert all(d[k]==v for k,v in study.summary(d['rows']).items())
    assert len(d['scores']['strike']['included'])==14 and len(d['scores']['hold']['included'])==8
    for row in d['rows']:
        for phase,w in row['windows'].items():
            assert abs(w['assigned']['seconds']-(.4 if phase=='strike' else .2))<1.e-10
            if phase=='hold':
                assert w['target']['path_deg']==0.
            if not row['sign']:
                assert w['assigned']==w['quiet']
