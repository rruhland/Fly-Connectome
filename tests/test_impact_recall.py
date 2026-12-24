import json

import numpy as np

from scripts.continual import impact_recall as job, impact_recall_score as score


def test_read_before_write_and_missing_read():
    learner = score.Response()
    assert learner.predict(1., -3.)['latest'] == 4.6
    learner.observe(dict(ratio=1.5, outgoing=3.))
    learner.observe(None)
    assert learner.predict(1., -3.)['latest'] == 3.
    learner.observe(dict(ratio=1.75, outgoing=4.))
    p = learner.predict(2., -3.)
    assert p['first'] == 4.5 and p['latest'] == 5.75 and p['last_speed'] == 4.


def test_matched_public_history_and_predictive_controls():
    d = json.loads((job.ROOT/'results.json').read_bytes())
    assert all(score.audit.digest(p) == h for p, h in d['pins'].items())
    for slot in range(4):
        run = score.audit.load(job.ROOT/f'case-{slot}.json.gz', set())
        for r in run['rows']:
            stock, medium = r['stock'], r['medium']
            n = stock['contact']
            assert n == medium['contact'] and n > 0
            assert stock['history'][:n] == medium['history'][:n]
    assert score.analyze(d['rows']) == {k: d[k] for k in ('paired','ordered','passed','subsets','schedule')}
    assert d['ordered'] == 24 and not d['passed']
    for row in d['schedule']:
        if row['index'] == 0:
            np.testing.assert_allclose(list(row['errors'].values()), row['errors']['fixed'])
