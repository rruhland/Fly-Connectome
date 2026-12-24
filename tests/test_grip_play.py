import json
import numpy as np

from scripts.continual import grip_play as play, grip_play_score as score


def test_impact_reading_only_affects_next_action(monkeypatch):
    # A win and a fault both end a stroke. The same readout runs in both cases.
    table = dict(centers=[.0, .1, -.1], choices=[0, 2, 1], pooled=0)
    for adaptive in (True, False):
        agent = play.Agent.__new__(play.Agent)
        agent.table, agent.adaptive = table, adaptive
        agent.arm = agent.shift = None
        agent.player = type('TestPlayer', (), dict(action=0))()
        for observed, expected in [(.18, 2), (None, 2), (-.20, 1), (.001, 0)]:
            monkeypatch.setattr(play, 'read', lambda *args: observed)
            agent.history = [1]
            previous = agent.player.action
            agent.player.entry = dict(action=previous)
            agent.finish()
            assert agent.player.action == (expected if adaptive else 0)
            assert agent.player.entry == dict(action=previous, observed=observed)
            assert not agent.history


def test_prior_hit_not_current_hit():
    rows = [dict(target=2, score=0, readings=[.2]), dict(target=2, score=1, readings=[-.2, None])]
    result = score.omissions([rows], dict(centers=[0., .1, -.1], choices=[0, 2, 1], pooled=0))
    assert result['all']['chosen'] == result['faults']['chosen'] == 1
    assert result['wins']['chosen'] == result['reverse']['chosen'] == 0


def test_all_games_and_switch_costs_included():
    d = json.loads((play.ROOT/'results.json').read_text())
    runs = d['runs']
    assert list(map(len, runs)) == [24]*4
    y = np.array([[g['score'] for g in panel] for panel in runs])
    assert score.compare(y[::2], y[1::2]) == d['full']
    assert d['changed']['online']['returns'] == 42
    assert d['changed']['frozen']['returns'] == 13
    assert d['changed']['saved']-d['changed']['lost'] == 10
    for row in runs:
        for g in row:
            assert len(g['moves']) == len(g['readings']) == g['score']+1
    assert score.geometry_audit(runs) == dict(decisions=149, compared=149, first=[None, None])


def test_geometry_audit_stops_on_first_difference():
    trace = [dict(moves=[0, 1, 0], readings=[.18, None, None])]
    assert score.geometry_audit([[], trace]) == dict(decisions=3, compared=2, first=[[0, 1]])
