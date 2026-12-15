import numpy as np
from scripts.continual import live_high as j, live_high_score as score


def test_strict_central_limits():
    assert j.central([.199,1.11])
    assert not j.central([-.20,1.2]) and not j.central([0.,1.10])


def test_wide_first_cue_disables_preparation_even_if_prediction_changes():
    class Example:
        def forecast(self,x):
            return np.array([x[0],1.2])
        def value(self,f,limits):
            return np.r_[np.ones(5),np.zeros(5)]
    limits = np.array([[.1]*5,[-2.]*5,[2.]*5])
    def command(prep,x):
        return prep.command([x,0.,1.,0.,-4.,-.25],np.zeros(5),limits)
    prep = j.Preparation(Example(),'central')
    assert command(prep,.3) is None and command(prep,0.) is None
    np.testing.assert_allclose(command(j.Preparation(Example(),'central'),0.),[.8]*5+[0.])
    assert command(j.Preparation(Example(),'high'),0.) is None


def test_matched_replay():
    result = score.report()
    assert j._read(j.ROOT/'results.json')==result
    assert all(c['passed'] for c in result['contrasts'].values())
    assert result['panels']['central']['total']==32
    assert sum(result['checks']['central']['leads'])==105
