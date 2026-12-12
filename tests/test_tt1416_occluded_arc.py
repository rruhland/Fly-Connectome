from scripts.experimental import tt1419_bridge_audit as audit
from scripts.experimental.tt4_transfer_trial import _read

review = audit.play.review


def test_occlusion_tradeoff_on_both_public_histories():
    result = review.run(save=False)
    assert result == _read(review.ROOT/'summary.json')['results']
    r = result['planes']
    assert r['all']['common']['planes']['ticks'] == 92
    assert r['stale']['available']['bridge']['estimates'] == 16
    assert r['stale']['available']['planes']['estimates'] == 11
    assert r['all']['common']['bridge']['position_mm'][1] < 62
    assert result['old_stock']['stale']['available']['bridge']['estimates'] == 0


def test_scored_pairs_and_first_command_change():
    result = audit.report()
    assert result == _read(audit.play.ROOT/'summary.json')
    assert result['outcomes']['bridge']['scores'] == [0, 2, 0, 0]
    assert result['matches'][2]['first_different_command'] == 81
