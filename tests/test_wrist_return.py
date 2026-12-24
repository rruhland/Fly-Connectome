import json
from pathlib import Path
import subprocess

import pytest
from scripts.continual import wrist_return_score as score


def test_wrist_time_and_repeated_stamps():
    obs = dict(now=.1, samples=[None], hand=[dict(stamp=.1)])
    row = dict(trace=[dict(obs=obs)], detections=[dict(gate=dict(read=.1), wrist=obs['hand'][0])])
    score.hands(row)
    obs['hand'][0]['stamp'] = .101
    with pytest.raises(AssertionError):
        score.hands(row)


def test_straight_descent_and_sign():
    subprocess.run(['node', '-e', """
    const {line,trend,aim}=require('./scripts/continual/wrist_return.cjs');
    const assert=require('node:assert/strict');
    const p=line([0,50,100,150,200].map(v=>({u:300-.2*v,v})));
    assert.equal(p.slope,-.2);
    assert.equal(p.u,280);
    const stationary=trend([{t:0,x:.02},{t:.03,x:.02}]);
    assert(Math.abs(stationary.v)<1e-12);
    assert(aim(stationary,.05,.04,6)>0);
    assert.equal(line([{u:1,v:50},{u:2,v:50}]),null);
    """], check=True)


def test_outlier_and_open_flight_accounting():
    results = json.loads((score.job.ROOT/'results.json').read_text())
    for path, value in results['hashes'].items():
        assert score.digest(Path(path)) == value
    for k in score.job.ROLES:
        assert score.audit.full.summary(results['groups'][k]) == results['scores'][k]
        assert len(results['waits'][k]) == 6
        assert all(not r['allowed'] and not r['wrote'] for r in results['waits'][k])
    assert results['effects']['play']['active']['drop_best'] == 21
    assert results['scores']['raw']['ends']['open'] == 1
    assert results['tests']['play']['behavior'] and not results['tests']['play']['settling']
