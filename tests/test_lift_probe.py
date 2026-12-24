import json
from pathlib import Path

import pytest

from scripts.continual import lift_probe as job, lift_probe_score as score


def test_interval_requires_two_available_forecasts():
    def read(n,time):
        return dict(started=True,stopped=False,effect=dict(n=n,request=dict(time=time),label=dict(n=n)))
    a,b = read(1,.4), read(2,.72)
    assert score.observed([a]) is None and score.observed([b]) is None
    assert score.observed([a,b])==pytest.approx(320.)
    assert score.observed([a,dict(b,stopped=True)]) is None
    assert score.observed([a,read(2,.98)]) is None


def test_retained_sign_and_missing_observations():
    groups = {k:[dict(seed=g,group=g,gate=.1,departure=None,public=value,actual_ms=value)
                 for g in range(4)] for k,value in [('more',315),('less',295)]}
    assert score.contrast(groups)['passed']
    for r in groups['more'][:2]:
        r['public'] = None
    assert not score.contrast(groups)['passed']


def test_probe_reproduction():
    d = json.loads((job.ROOT/'results.json').read_text())
    assert all(score.base.digest(Path(p))==h for p,h in d['hashes'].items())
    assert score.contrast(d['groups']) == d['contrast']
    for k,v in d['groups'].items():
        assert score.audit.full.summary(v)==d['scores'][k]
        assert len(d['waits'][k])==4 and all(not w['wrote'] and not w['allowed'] for w in d['waits'][k])
