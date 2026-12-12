from pathlib import Path

from scripts.experimental import tt1531_feed_review as review
from scripts.experimental.tt4_transfer_trial import _read

S = review.S


def test_response_from_only_table_tracks_and_encoders():
    plan, table = _read(S.PLAN), _read(S.TABLE)
    for k, response in plan['feed'].items():
        h = [_read(Path(row['source']))['history'] for row in table['groups'][k]['rows']]
        assert S.prior(h) == response == table['response'][k]
    assert plan['game'] == _read(S.T.trial.C.MODEL)['restitution']


def test_paired_first_apex_and_public_action_reconstruction():
    result = review.analyze()
    assert result == _read(S.ROOT/'summary.json')
    plan = _read(S.PLAN)
    assert len(result['rows']) == len(plan['physics'])*len(plan['seeds'])
    for r in result['rows']:
        assert all(r[a]['rise_mm'] is not None for a in S.ARMS)
        if r['first_action_change'] is None:
            assert r['feed']['rise_mm'] == r['game']['rise_mm']
