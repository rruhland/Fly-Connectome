import numpy as np
from scripts.continual import wide_opening as trial, wide_opening_score as score


def test_prediction_threshold():
    assert [trial.correction(x) for x in [-.26,-.25,0,.25,.26]]==[-1,0,0,0,1]


def test_cut_nominal_and_sensitivity():
    d = score.report()
    assert trial._read(trial.ROOT/'results.json')==d and d['passed']
    assert {row['launch'] for row in d['wide'] if row['legal']==[False,True,False]}=={11598,12320,5027,5366}
    assert len(d['wide'])==12 and all(row['legal'][1] for row in d['wide'])
    with np.load(trial.DATA) as f:
        assert len(f['index'])==116
        assert np.all(f['approach'][f['first'],:,18]==1)
        for i in range(3):
            assert (f['first']&(f['index'][:,0]==i)).sum()==16
