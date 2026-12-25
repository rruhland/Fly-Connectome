import json
import numpy as np
from scripts.continual import cycle_prior_score as trial


def test_period_and_no_phase_assumption():
    c = trial.kernel(12,8)
    assert np.allclose(c,c.T)
    assert np.linalg.eigvalsh(c).min()>.149999
    np.testing.assert_allclose(c[:4,:4],c[3:7,3:7])
    np.testing.assert_allclose(c[0,[0,4,8]],[1,-.85,.85])


def test_use_only_completed_preceding_flights():
    d = json.loads((trial.ROOT/'results.json').read_text())
    assert d['screen']==trial.screen(d)
    for report in d['counts']:
        assert len(report['adapt'])==len(report['fixed'])==9
        lessons = []
        for a,b in zip(report['adapt'],report['fixed']):
            assert b['period']==report['fixed'][0]['period']
            assert np.isclose(a['period'],np.mean(lessons) if lessons else b['period'])
            if a['lesson'] is not None:
                lessons.append(a['lesson'])
        assert a['n']==b['n']==0 and a['lesson'] is b['lesson'] is None
