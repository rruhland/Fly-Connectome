import json
from copy import deepcopy

import pytest

from scripts.continual import stroke_replication as study, stroke_replication_score as score
from scripts.continual import mount_clearance as clearance


def test_optical_fit_checks_decision_before_update():
    r = dict(history=0, revision=dict(gain=0., delta=[.03, 0., 0.], weight=1., later=[.03, 0., 0.]),
             choice=dict(f=[0., 0., 0.]))
    games = [dict(requests=[r], history=1)]
    fit, n = study.fit(games)
    assert fit.read() == .5 and n == 1
    r['revision']['gain'] = .5
    with pytest.raises(AssertionError):
        study.fit(games)


def test_replay_sharing_requires_equal_actions_and_observations():
    g = dict(returns=0, points=[dict(times=[.03], actions=[[0]], obs=[[0]], events=[])])
    groups = [[deepcopy(g)] for _ in range(4)]
    groups[1][0]['points'][0]['times'] = [34.]
    groups[2][0]['points'][0]['actions'][0][0] = .0001
    groups[3][0]['points'][0]['obs'][0][0] = .0001
    parts = score.proof.groups(groups)
    assert sorted(refs for part in parts for _, refs in part) == [[0, 1], [2], [3]]


def test_all_roles_reproduce_updates_and_effects():
    d = json.loads((study.ROOT/'results.json').read_text())
    read = score._read
    gs = {k: read(score.proof.play(i))['games'] for i, k in enumerate(study.ROLES)}
    gain, n = study.fit(read(study.PRACTICE)['games'])
    assert n == 183
    for role, games in gs.items():
        assert len(games) == 24
        assert score.audit(games, role, gain, n) == d['updates'][role]
    assert score.effects(d['stats'], gs) == d['comparisons']
    assert d['unique'] == sum(map(len, score.proof.groups(list(gs.values()))))
    assert d['comparisons']['carry-reset']['without_best'] == 12
    assert not d['comparisons']['continue-fixed']['passed']
    assert not d['replicated']


def test_retrospective_revision_coverage():
    for file, expected in [(study.PRACTICE, (3, 2, 20, 3, 12)), (score.proof.play(0), (11, 10, 21, 1, 12))]:
        games = score._read(file)['games']
        short = [g for g in games if g['returns'] <= 2]
        unchanged = sum(not any(r['revision']['changed'] for r in g['requests']) for g in short)
        outside = sum(g['requests'][-1]['revision']['length'] > 4 for g in games)
        steep = [i < g['returns'] for g in games for i, r in enumerate(g['requests'])
                 if i and r['choice']['f'][1] < 1. and r['choice']['f'][5] < -.7]
        assert (len(short), unchanged, outside, sum(steep), len(steep)) == expected


def test_posture_margin_and_controls():
    q = dict(radial=.055, axial=-.006, error=.65, excess=.009, sink=0., forward=.05)
    assert clearance.screen(q)
    for k, v in dict(radial=.056, axial=.007, error=.66, excess=.01, sink=.001, forward=.049).items():
        assert not clearance.screen(dict(q, **{k: v}))
    d = json.loads((clearance.ROOT/'results.json').read_text())
    assert len(d['terminal']) == 24 and len(d['rows']) == 14 and not d['expanded']
    for k, counts in d['counts'].items():
        assert counts[0] == 0
        for r in d['rows']:
            v = r['options'][k]
            assert v['ok'] == (clearance.screen(v) and v['depth'] <= -1.369)
        assert counts == [sum(r['options'][k]['ok'] for r in d['rows'] if r['fixture'] == b)
                          for b in (True, False)]
