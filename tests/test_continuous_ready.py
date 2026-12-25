import json
import numpy as np
import pytest

from scripts.continual import continuous_ready_score as study
from scripts.continual.continuous_ready import estimates


def test_returns_use_only_previous_measurement_and_issued_origin():
    r = dict(detections=[],prefix=dict(origin=[0.,.1,.2,.3,0.]),estimate=1.)
    assert estimates(r,3.)==dict(learn=1.,keep=1.,level=0.)
    observed = []
    for g in range(4):
        for p,*_ in study.run.cases(g):
            label = p['lesson']['adjusted']
            slope = json.loads(study.run.PRIOR.read_text())['slope']
            assert estimates(p,slope)['learn']==pytest.approx(label-sum(p['prefix']['origin']))
            observed.append(p['seed'])
    assert len(observed)==16 and len(set(observed))==12


def test_regrade_and_boundaries():
    d = study.load(study.ROOT/'results.json',set())
    assert all(d[k]==v for k,v in study.grade(d['groups'],d['waits'],d['holds'],d['before']).items())
    for g in range(4):
        rows = iter(study.sim.play.read(study.run.path(g)))
        for parent,*_ in study.run.cases(g):
            batch = [next(rows) for _ in study.ROLES]
            assert all(r['prefix']['prep'][0]['measured']==batch[0]['prefix']['prep'][0]['measured'] for r in batch)
            for r in batch:
                study.check_return(r,parent)
                assert np.array_equal(r['trace'][0]['issued'],r['prefix']['origin'])
