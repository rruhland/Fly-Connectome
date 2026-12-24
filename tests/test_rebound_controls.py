import json
from pathlib import Path

import pytest

from scripts.continual import rebound_controls as job, rebound_controls_score as score


def test_first_exposure_and_reflection():
    assert all(job.retrieve(k,None) is None for k in job.ROLES)
    assert job.retrieve('constant',.82)==.72
    assert job.retrieve('first',.71)==.71
    assert job.retrieve('reflect',.71)==pytest.approx(.89)


def test_coverage_of_controls():
    d = json.loads((job.ROOT/'results.json').read_text())
    assert all(score.base.digest(Path(p))==h for p,h in d['hashes'].items())
    assert all(d[k]==v for k,v in score.grade(d['groups'],d['waits'],d['holds']).items())
    assert len(d['groups'])==5 and not d['passed']
    assert d['paired']['repeat']['constant']['triple']['net']==2
    assert d['paired']['switch']['constant']['triple']['net']==-2
    assert all(len(v)==4 and all(not w['wrote'] and not w['allowed'] for w in v) for v in d['waits'].values())
    rows = [r for g in job.room.ROOMS for r in job.sim.play.read(job.path(g))]
    assert len(rows)==84 and sum(r['source'] is None for r in rows)==65
