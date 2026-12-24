import json

import numpy as np

from scripts.continual import flight_lessons as job, flight_lessons_score as score


def test_classify_without_terminal_metadata():
    out = [0, -.3, .82, 0, 2, -1]
    retreat = [0, -.3, .80, 0, -2, 1]
    deep = [0, 1.4, 1., 0, 1, -2]
    assert job.classify(False, [retreat, None, out]) == 'unseen'
    assert job.classify(False, [None, out, out]) == 'short'
    assert job.classify(False, [out, deep]) == 'deep'
    assert job.classify(True, [out, out]) == 'won'


def test_no_current_award_or_simulator_input_and_no_alternative_feedback():
    r = json.loads((job.ROOT/'results.json').read_bytes())
    practice, *panels = r['rows']
    for k, runs in r['records'].items():
        for panel, result in zip(panels, runs, strict=True):
            trace = job.stream(k, practice, panel)
            assert score.evaluate(panel, trace) == result
            if k == 'diagnosis':
                continue
            # Only a public cue and previous public lessons are needed.
            small = [{key: row[key] for key in ('key', 'full', 'early')} for row in panel]
            small[-1].update(full='won', early='won')
            assert job.stream(k, practice, small) == trace
            np.testing.assert_allclose([sum(a['p']) for a in trace], 1.)
    assert score.decision(r['records']) == dict(passed=False, differences=r['differences'])
    assert all(score.digest(k) == v for k, v in r['pins'].items())
