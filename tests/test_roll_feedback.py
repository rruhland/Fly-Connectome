import json
from pathlib import Path

import pytest

from scripts.continual import roll_feedback as job, roll_feedback_score as score


def test_alignment_uses_early_request_and_matching_time():
    def tick(i,value):
        return dict(i=i,across=dict(ask=value),measured=[0,0,0,0,i])
    row = dict(trace=[tick(i,0. if i==5 else .1) for i in range(10)],
               contacts=[{},dict(time=7.5/30)])
    a, = score.alignment(row)
    assert a['n'] == 2 and a['tick'] == 5 and a['error'] == 7.5


def test_received_joint_response_and_shift():
    rows = job.sim.play.read(job.path(2))
    for k in ('online','shift'):
        row = next(r for r in rows if r['role']==k and r['seed']==86409)
        score.check_weights(row)
        t = next(t for t in row['trace'] if t['roll'] and t['roll']['goal'])
        t['roll']['w'][0] += .01
        with pytest.raises(AssertionError):
            score.check_weights(row)


def test_preserve_behavioral_losses():
    d = json.loads((job.ROOT/'results.json').read_text())
    assert all(score.base.digest(Path(p)) == h for p,h in d['hashes'].items())
    assert all(d[k] == v for k,v in score.grade(d['groups'],d['waits'],d['holds']).items())
    assert d['mae']['follow'] < d['mae']['online'] < d['mae']['table']
    assert not d['passed'] and d['effects']['table']['triple']['net'] == -1
    for k in job.ROLES:
        assert len(d['groups'][k]) == 8 and len(d['waits'][k]) == 4
        assert all(not w['allowed'] and not w['wrote'] for w in d['waits'][k])
