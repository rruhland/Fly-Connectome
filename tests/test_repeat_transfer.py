import json
import numpy as np

from scripts.continual import repeat_transfer_score as audit
from scripts.continual.flight_lessons_score import load


def test_time_scaled_memory():
    state = json.loads(audit.PRIOR.read_text())
    assert audit.study.train()==state
    lags = np.array(state['lags'])
    for ratio in (.65,1.,1.4,2.75):
        warped = audit.stretch(lags,ratio,15)
        if ratio==1:
            np.testing.assert_array_equal(warped,lags[:16])
        assert np.linalg.eigvalsh(audit.inverse.covariance(warped,15)).min()>0


def test_new_drop_actions():
    d = load(audit.ROOT/'results.json',set())
    counts = dict.fromkeys(audit.ROLES,0)
    for g in range(4):
        for row in audit.sim.job.sim.play.read(audit.ROOT/f'part-{g}.json.gz'):
            counts[row['role']] += audit.check(row,None)
    assert counts==d['audited'] and min(counts.values())>0
    assert audit.decide(d)==d['checks']
    assert all(d['checks'].values())==d['advance']
