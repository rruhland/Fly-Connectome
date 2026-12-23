import json
import pytest
from scripts.continual.settling_switch_score import ROOT, Regression, run, interpolate, roll


def test_only_interpolate_with_sufficient_past_coverage():
    points = [(0., 2.), (.03, 4.), (.13, 6.)]
    assert interpolate(points, -.01) is None
    assert interpolate(points, .015) == pytest.approx(3.)
    assert interpolate(points, .1) is None
    assert interpolate(points, .14) is None


def test_truncated_input_matches_complete_replay():
    record = json.loads((ROOT/'case-52.json').read_text())
    images = [(r['available'], r['exposure'], r['seen']['both']['corrected']
               if r['seen']['both'] else None) for r in record['views']]
    reads = record['reads']

    def replay(n):
        partial = [r for r in images if r[0] <= reads[n-1]['t']]
        return run(reads[:n], partial, {'online': Regression(), 'frozen': Regression()}, True)
    full, labels = replay(len(reads))
    assert labels > 0
    assert all(r['frozen'] == 0 for r in full if r is not None)
    assert any(r['online'] != 0 for r in full if r is not None)
    for n in range(1, len(reads)):
        prefix, count = replay(n)
        assert prefix == full[:n]
        if reads[n-1]['t'] < .14:
            assert count == 0


def test_scoring_truth_has_no_effect_on_issued_predictions():
    records = [json.loads((ROOT/f'case-{k}.json').read_text()) for k in range(51,59)]
    a = roll(records, 'both')
    for trial in records:
        trial['truth'] = [None if y is None else 0. for y in trial['truth']]
    b = roll(records, 'both')
    assert a['predictions_digest'] == b['predictions_digest']
    assert a['labels'] == b['labels']
    assert b['test']['zero'] == 0. < a['test']['zero']
    assert a['test']['coverage'] == b['test']['coverage']
