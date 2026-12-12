"""Recount native wrist-only points and compare matched first trajectories."""
from pathlib import Path

import numpy as np

from . import tt1349_wrist_api as api, tt1176_camera_review as audit
from .tt4_transfer_trial import _read, _write, _hash

trial, practice, panel = api.trial, api.practice, api.panel
history, rig = panel.history, panel.rig


def grades(save=False):
    public = _read(history.PUBLIC)
    data = _read(history.GRADES)
    assert public['protocol'] == data['protocol'] == _hash(history.PLAN)
    assert data['public'] == _hash(history.PUBLIC)
    all_rows = []
    deliveries = []
    for g, observations, rows in zip(history.games(), public['games'], data['games'], strict=True):
        point, = g['points']
        assert observations['rgb'] == point['rgb']
        assert len(rows) == len(point['actions'])
        for i, packet in enumerate(observations['packets']):
            rows[2*i]['area'] = None if packet is None else packet['area']
        all_rows.extend(rows)
        incoming = [e['step'] for e in point['events'] if e['kind'] == 'contact' and e['side'] == -1]
        for t, stop in zip(incoming, incoming[1:]+[len(rows)], strict=True):
            contacts = [e['step'] for e in point['events'] if e['kind'] == 'contact'
                        and e['side'] == 1 and t < e['step'] <= stop]
            window = audit.inputs(dict(trace=rows[t:stop], events=[]))
            visible = [v['area'] is not None for k,v in window.items() if not (k+t)%2]
            deliveries.append(dict(index=g['index'], contact=bool(contacts), exposures=len(visible),
                sightings=sum(visible), **audit.optical('stock', list(window.values()))))
        point['score'] = len(point['counted_times'])
        point['trace'] = rows
        yield g
    summary = dict(total=panel.C.evaluate(all_rows)['stock'], deliveries=deliveries, controls=len(all_rows))
    summary.update(public=_hash(history.PUBLIC), grades=_hash(history.GRADES))
    if save:
        _write(history.ROOT/'summary.json', summary)
    else:
        assert summary == _read(history.ROOT/'summary.json')


def compare(old, deck, role):
    stock = role == 'stock'
    cap = trial.CAP if role == 'look' else panel.CAP
    paths = []
    checked = []
    counts = []
    for i, base in enumerate(old):
        path = (panel.source.path('wrist', i) if stock else
                trial.path(i) if role == 'look' else panel.path(role, i))
        game = base if stock else _read(path)
        if not stock:
            assert game['role'] == role and game['index'] == i
            assert game['fit'] == _hash(rig.J.FIT)
            assert game['before'] == audit.digest(panel.initial(old, i))
            assert game['end']['rule'] == base['end']['table']['rule']
            expected = _read(rig.path('common134', 0))['hardware']
            actual = game['hardware'].copy()
            # TT1349 measures at the last practice posture, TT1347 at setup.
            assert min(expected.pop('gap_m'), actual.pop('gap_m')) > .0025
            assert actual == expected
            assert game['protocol'] == _hash(trial.PLAN if role == 'look' else panel.PLAN)
            if role == 'look':
                assert game['pose'] == _hash(practice.FIT)
        checked.append(audit.audit(game, deck, cap))
        counts.append(game['returns'])
        paths.append(_hash(path))
    return dict(scores=counts, total=sum(counts), hashes=paths), checked


def report(save=False):
    p, (deck, _) = trial.checked()
    fit = _read(practice.FIT)
    check = _read(api.CHECK)
    assert check['script'] == _hash(Path(api.__file__)) and check['fit'] == _hash(practice.FIT)
    assert fit['protocol'] == _hash(trial.PLAN)
    keys = fit['keys']
    assert len(keys) == len(p['poses']) == 14
    assert [k[:2] for k in keys[:len(trial.PREFIX)]] == _read(trial.PLAN)['prefix']
    for pose, key in zip(p['poses'], keys, strict=True):
        assert key[2] == -np.linalg.norm(pose)
    for row in [*check['rows'], *fit['logs'], fit['winner']]:
        index = p['poses'].index(row['pose'])
        assert list(practice.key(row)) == keys[index]
    assert fit['winner']['pose'] == fit['pose'] == p['poses'][keys.index(max(keys))]
    old = list(grades(save))
    data, points = {}, {}
    for role in ('stock', *panel.ROLES, 'look'):
        data[role], points[role] = compare(old, deck, role)
    # Use exact common first-delivery ticks, even if different arms make earlier contact.
    matched = {k:[] for k in data}
    for i in range(len(old)):
        assert len({pt[i][0] for pt in points.values()}) == 1
        groups = {role:audit.inputs(v[i][1]) for role,v in points.items()}
        common = set.intersection(*(set(rows) for rows in groups.values()))
        assert common
        for t in sorted(common):
            for role, rows in groups.items():
                assert rows[t]['evaluation'] == groups['stock'][t]['evaluation']
                matched[role].append((t, rows[t]))
    for role, rows in matched.items():
        frames = [r for t, r in rows if not t%2]
        data[role]['first'] = dict(exposures=len(frames), sightings=sum(r['area'] is not None for r in frames),
            **audit.optical(role, [r for t,r in rows]))
    return dict(protocol=_hash(trial.PLAN), script=_hash(Path(__file__)), history=_hash(history.ROOT/'summary.json'),
                fit=_hash(practice.FIT), visibility=_hash(api.CHECK), results=data)


if __name__ == '__main__':
    result = report(save=True)
    _write(trial.ROOT/'summary.json', result)
    print(_read(history.ROOT/'summary.json'))
    for role, data in result['results'].items():
        print(role, data['scores'], data['first'])
