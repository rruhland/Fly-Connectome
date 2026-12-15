import numpy as np
from scripts.continual import nominal_bank, recall_games as live, recall_limits, recall_writes


def test_session_restarts_at_panel_and_writes_only_measured_cues():
    with live.context():
        for panel in (0, 1):
            data = live._read(live.ROOT/f'panel-{panel}/results.json')
            for role in ('frozen', 'online'):
                n = 103
                records = data['checks'][role]['records']
                for slot in range(4):
                    session = live.run.Session(panel, slot, role)
                    assert session.start == n
                    for row in records:
                        if row['game']//4 == slot:
                            assert row['prior'] == n
                            if row['label'] is not None:
                                assert row['cue'] < row['label']
                                n += int(role == 'online')
                    with np.load(live.run.folder(panel, slot, role)/'observer.npz') as bank:
                        assert n == int(bank['n'])


def test_first_and_later_decomposition_includes_all_opponent_replies():
    result = recall_limits.report()
    for name, player in result['players'].items():
        rows = result['rows'][name]
        assert player['first']['n'] == 28
        assert len(rows) == player['total'] == 28 + player['later']['n']
        assert sum(r['won'] for r in rows) == player['later']['n']
        if name != 'stock':
            assert all(r['source'] is not None for r in rows)
            assert all(r['label_margin_ms'] > 0 for r in rows if r['result'] != 'miss')


def test_failure_removal_and_middle_control():
    result = nominal_bank.report()
    assert sum(r['match'] < 0 for r in result['records']) == result['extra'] == 2
    assert [sum(p[k]['total'] for p in result['panels']) for k in ('blind','nominal','full')] == [32,33,35]
    assert result['panels'][1]['nominal']['lost'] == [8776]


def test_counterfactual_next_launch_only_observes_earlier_games():
    results = recall_writes.report()
    for panel, d in enumerate(results['panels']):
        games = live._read(live.ROOT/f'panel-{panel}/results.json')
        data = live._read(recall_writes.ROOT/f'panel-{panel}.json')
        observations = games['checks']['online']['records']
        assert len(data['rows']) == d['n'] == 16-games['players']['online']['zeros']
        for row in data['rows']:
            earlier = [r for r in observations if r['label'] is not None and r['game'] < row['game']]
            assert all(r['launch'] != row['launch'] for r in earlier)
            assert row['prior'] == [sum(r['paid'] == won for r in earlier) for won in (True, False)]
