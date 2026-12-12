from scripts.experimental import tt1235_switch_coverage as audit
from scripts.experimental.tt4_transfer_trial import _hash, _read


def test_blocked_reply_is_neither_playable_nor_an_arm_failure():
    folder = audit.ROOT.parent/'tt1203_fresh_switch'
    game = _read(folder/'prior-04.json.gz')
    paths, rows, blocked = audit.record_game(game, 4)
    assert [(r['start'], r['point'], r['leg'], r['launch']) for r in blocked] == [(4, 1, 1, 8349)]
    assert len(paths) == len(rows) == 2
    assert all((r['point'], r['i']) != (1, 1) for r in rows)

    game = _read(audit.ROOT.parent/'tt1187_switch_games'/'prior-08.json.gz')
    paths, _, blocked = audit.record_game(game, 8)
    assert not blocked
    final = list(audit.flight.witnesses(paths))[-1]
    assert not final['touch']
    assert final['proofs'] or final['extra_support']


def test_higher_patch_is_exposure_even_if_legal_touch_is_lower():
    row = dict(launch=1, paid=True, touch=[.05, -1.5, 1.19],
               proofs=[dict(cell=[0, 25, 2], state=[.54, .05, -1.30, 1.26, 0., -3., 0.])],
               extra_support=None)
    report = audit.sector_report([row])['high_125']
    assert report['offers'] == report['legal'] == 1
    assert report['touches_in_sector'] == report['legal_touches_in_sector'] == 0
    grid = audit.spatial([row], {(0, 25), (0, 23), (-1, 20)}, 2, [(-1, 20)])
    assert grid['available'] == 2
    assert grid['distinct_max'] == 1
    assert grid['missing_reference_paid'] == [[-1, 20]]


def test_archive_keeps_landing_coverage_and_opponent_replies_distinct():
    summary = _read(audit.ROOT/'summary.json')
    ledger = audit.ROOT/'replies.json.gz'
    assert _hash(ledger) == summary['receipts_sha256']
    reports = summary['cohorts']
    assert reports['fresh_prior']['deliveries']['playable_replies'] == 25
    assert reports['fresh_prior']['deliveries']['legal_arm_returns'] == 27
    combined = reports['all_switch']
    assert combined['overall'] == dict(offers=95, legal=48, touches=84, starts=25, no_reach_evidence=0)
    assert combined['spatial']['2d']['available'] == 32
    assert combined['spatial']['2d']['supported'] == 67
    assert len(combined['spatial']['2d']['missing_reference_paid']) == 13
