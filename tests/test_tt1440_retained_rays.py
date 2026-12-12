from scripts.experimental import tt1444_retention_audit as audit
from scripts.experimental.tt4_transfer_trial import _read


def test_replayed_optical_state_and_expired_forecasts():
    archived = _read(audit.review.ROOT/'summary.json')
    result = audit.review.run(save=False)
    assert result == archived['results'] and archived['controls'] == 2768
    motions = result['planes']['all']
    assert motions['common']['retained'] == motions['common']['bridge']
    assert motions['output_changes'] == 5
    assert [motions['available'][k]['estimates'] for k in audit.review.KEYS] == [92,101,96]


def test_live_comparison_and_paired_last_tick():
    result = audit.report()
    assert result == _read(audit.study.ROOT/'summary.json')
    assert result['games']['retained']['scores'] == [0,2,2,0]
    for prefix in ('00','01','10','11'):
        a, b = [_read(audit.trial.path(prefix+bit)) for bit in '01']
        assert audit.first(a,b) == 83
        assert a['raw'] == b['raw']
        assert a['points'][0]['trace'][:83] == b['points'][0]['trace'][:83]
        assert (a['returns'], b['returns']) == (0,2)
