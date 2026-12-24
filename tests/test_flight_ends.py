import json
from pathlib import Path

from scripts.continual import flight_ends as tails, flight_ends_score as score


def test_complete_paired_duration():
    tasks = list(tails.tasks())
    d = json.loads((tails.ROOT/'results.json').read_text())
    assert all(score.first.base.digest(Path(p)) == h for p,h in d['hashes'].items())
    assert {(s,k) for g,s,k in tasks} == {(v['seed'],v['role']) for v in d['expiries']}
    assert len(tasks) == len(d['expiries']) == 6
    assert all(d[k]==v for k,v in score.grade(d['groups']).items())
    assert not d['advantage']
    assert d['effects']['center-original']['active']['drop_best'] == 32
    assert {r['median_run'] for r in d['scores'].values()} == {2.5}
    assert d['scores']['center']['ends']['open'] == 2


def test_leave_one_out():
    data = json.loads((tails.ROOT/'results.json').read_text())
    for effect in data['effects'].values():
        for k in ('active','band'):
            values = [sum(r[k] for r in effect['records'] if r['seed'] != int(seed))
                      for seed in effect['excluded']]
            assert values == [a[k] for a in effect['excluded'].values()]
            assert min(values) == effect[k]['drop_best']
