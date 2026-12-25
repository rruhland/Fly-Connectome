import json
import numpy as np

from scripts.continual import flight_covariance_score as study


def test_kernel_conditions_against_recorded_increments():
    d = json.loads((study.ROOT/'results.json').read_text())
    counts = dict.fromkeys(study.ROLES,0)
    for g in range(4):
        for r in study.sim.job.sim.play.read(study.ROOT/f'part-{g}.json.gz'):
            if r['level'] is not None:
                counts[r['role']] += study.check(r,None)
    assert counts==d['audited']
    assert all(np.isclose(v['seconds'],d['matched']['base']['seconds']) for v in d['matched'].values())
    checks = study.previous.decide(dict(d,scores=dict(d['scores'],prior=d['scores']['target'])))
    assert checks.pop('motion')==d['full_motion']
    assert checks==d['checks'] and all(checks.values())==d['advance']
