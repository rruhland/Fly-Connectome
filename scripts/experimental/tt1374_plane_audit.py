"""Independent event recount, paired optical errors and optional native verification."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from . import tt1349_wrist_review as prior, tt1374_plane_pairs as test
from .tt4_transfer_trial import _hash, _read, _write

pilot, rig, panel = test.pilot, test.rig, test.panel
audit = prior.audit


def files():
    deck, games = pilot.checked()
    for i in range(4):
        for role in pilot.ROLES:
            yield pilot, deck, role, i, panel.initial(games, i)
    deck = test.checked()
    for i in test.INDICES:
        for role in test.ROLES:
            yield test, deck, role, i, _read(test.START)


def witness():
    """Reissue only recorded commands and check every RGB hash, grade and event."""
    logs = {}
    with rig.setup(0, 'common134') as (env, fit):
        for study, _, role, i, _ in files():
            path = study.path(role, i)
            game = _read(path)
            for point in game['points']:
                arena = env[0]
                rgb = sha256()
                with panel.C.S.C.NEAR.local.partner.enabled([]):
                    arena.launch(point['shot'], card=point['card'])
                    arena.partner.reset(seed=point['card']['seed'])
                    for t, action in enumerate(point['actions']):
                        if t % 2 == 0:
                            rgb.update(arena.render_wrist().tobytes())
                        assert np.array_equal(np.r_[arena.ball, arena.velocity],
                                              point['trace'][t]['evaluation'])
                        end, truncated, _ = panel.C.O.advance(arena, action)
                        assert not truncated
                        if end:
                            assert t + 1 == len(point['actions'])
                    assert end or point['reason'] == 'cap'
                    assert rgb.hexdigest() == point['rgb']
                    assert audit.digest(arena.events) == audit.digest(point['events'])
                    assert audit.digest(arena.point_placements()) == point['placements']
            logs[str(path)] = dict(sha256=_hash(path), controls=sum(
                len(pt['actions']) for pt in game['points']))
            print(path, rig.cpu(), flush=True)
    _write(test.ROOT/'replay.json', dict(script=_hash(Path(__file__)), games=logs))


def audit_game(study, deck, role, i, initial):
    path = study.path(role, i)
    game = _read(path)
    assert game['index'] == i and game['role'] == role
    assert game['protocol'] == _hash(study.PLAN) and game['fit'] == _hash(rig.J.FIT)
    assert game['before'] == audit.digest(initial) and game['end']['rule'] == initial['rule']
    reference = _read(rig.path('common134', 0))['hardware']
    actual = game['hardware'].copy()
    assert min(actual.pop('gap_m'), reference.pop('gap_m')) > .0025 and actual == reference
    checked = audit.audit(game, deck, study.CAP)
    return game, checked


def results(study):
    replay = _read(test.ROOT/'replay.json')
    assert replay['script'] == _hash(Path(__file__))
    records, points = {}, {}
    for experiment, deck, role, i, initial in files():
        if experiment != study:
            continue
        game, checked = audit_game(study, deck, role, i, initial)
        path = study.path(role, i)
        verified = replay['games'][str(path)]
        assert verified['sha256'] == _hash(path)
        points.setdefault(role, []).append(checked)
        data = records.setdefault(role, dict(scores=[], censored=[], assignments=[], controls=0))
        data['scores'].append(game['returns'])
        data['censored'].append(game['points'][-1]['reason'] == 'cap')
        data['assignments'].append(deck['assessment'][i]['id'])
        data['controls'] += verified['controls']
    if study == pilot:
        old = list(prior.grades())
        for role in ('stock', 'look'):
            records[role], points[role] = prior.compare(old, deck=_read(panel.source.PLAN)['deck'], role=role)
            records[role]['censored'] = [False] * len(old)
    for data in records.values():
        data['total'] = sum(data['scores'])
        data['complete'] = data['censored'].count(False)
    comparisons = [('stock', 'ordinary'), ('look', 'practiced')] if study == pilot else [test.ROLES]
    pairs = {k:audit.pair(k, j, records, points) for k, j in comparisons}
    return dict(script=_hash(Path(__file__)), plan=_hash(study.PLAN),
                witness=_hash(test.ROOT/'replay.json'), records=records, first=pairs)


if __name__ == '__main__':
    if 'replay' in sys.argv:
        witness()
    for experiment in (pilot, test):
        summary = results(experiment)
        _write(experiment.ROOT/'summary.json', summary)
        print(summary)
