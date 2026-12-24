import json

import pytest

from scripts.continual import diverse_ends_score as score

tails = score.tails


def test_allow_resolving_height_only():
    first = dict(seed=1, role='r', prefix={}, trace=[{'issued': [1]}],
                 detections=[{'hand': 2}], contacts=[dict(speed=.1, rise=.02)])
    long = dict(first, contacts=[dict(speed=.1, rise=.1)], trace=first['trace']+[{'issued': [2]}])
    tails.compare(long, first)
    for error in (dict(trace=[{'issued': [0]}]), dict(detections=[]), dict(contacts=[dict(speed=.2)])):
        with pytest.raises(AssertionError):
            tails.compare(dict(long, **error), first)


def test_full_roster():
    result = json.loads((tails.ROOT/'results.json').read_text())
    assert all(score.first.base.digest(p) == v for p, v in result['hashes'].items())
    original = json.loads((score.job.ROOT/'results.json').read_text())
    records = {(r['record']['seed'], r['role']): r['record'] for r in result['extensions']}
    assert set(records) == {(s, k) for g, s, k in tails.tasks()}
    for k, rows in original['groups'].items():
        scored = [records.get((r['seed'], k), r) for r in rows]
        assert result['scores'][k] == score.audit.full.summary(scored)
    assert result['checks'] == score.first.decide(result['scores'], result['effects'],
                                                  original['motion'], original['settle'])['checks']
