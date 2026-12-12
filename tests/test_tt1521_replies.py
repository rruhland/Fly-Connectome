"""Verify native incremental answers and unchanged protected sequences."""
from pathlib import Path
from types import SimpleNamespace

from scripts.experimental import tt1521_replies as trial
from scripts.experimental.tt4_transfer_trial import _read, _hash


def test_no_rescue_on_opening_or_existing_answer():
    for accepted, leg in ((True, 2), (False, 0)):
        report = dict(accepted=accepted)
        p = SimpleNamespace(requests=[{}]*(leg+1))
        assert trial.fix.last_attempt(p, lambda _: report) is report


def test_matched_opportunities_and_physical_answers():
    report = _read(trial.ROOT/'replay.json.gz')
    assert all(_hash(Path(f)) == h for f,h in report['pins'].items())
    gains = set()
    for row in report['rows']:
        src = _read(Path(row['source']))
        pt = src['points'][0] if 'points' in src else src['rows'][0]['new_point']
        after = row['after']
        assert trial.W.native_stats(after['events']) == after['stats']
        assert trial.W.native_stats(pt['events']) == row['before']
        k = row['through_award']
        assert after['events'][:k] == pt['events'][:k]
        assert not after['clearance']['penetration_samples']
        assert row['transitions'] == list(trial.changes.offers(after))
        if row['exact']:
            assert pt['events'] == after['events'] and pt['placements'] == after['placements']
        else:
            gains.add(row['launch'])
            assert after['stats']['answered'] == row['before']['answered'] + 1
            assert after['stats']['near'] == row['before']['near']
            assert after['events'][k-1]['kind']=='legal_return' and after['events'][k-1]['side']==1
            assert row['actual_patch']['cad_clearance_m'] > 0.
            assert row['actual_patch']['radial_m'] <= .046
            delivery = after['placements']['delivered'][-1]
            assert delivery['near_bounce']['time'] > delivery['far_contact']['time']
            assert any(c['time_s']==delivery['far_contact']['time'] and c['player']==trial.W.CARRIAGE
                       for c in after['contacts'])
    assert {3201, 2871} <= gains
