"""Check TT1054 carried memories, assignment streams and independent receipts."""
from pathlib import Path
from statistics import median

import numpy as np
from scipy.spatial.transform import Rotation

from . import tt1054_witness as witness, tt1054_prefix as prefix, tt1054_fixture as fixture
from .tt4_transfer_trial import _hash, _read, _write
from .tt19_view_full_game import digest_json

race = witness.race
ROLES = ('wrist', 'online')


def receipt(path, game, source):
    r = _read(path)
    assert r['source'] == _hash(source) and r['script'] == _hash(Path(witness.__file__))
    assert r['protocol'] == game['protocol'] and r['returns'] == game['returns']
    for row, pt in zip(r['points'], game['points'], strict=True):
        assert row['controls'] == len(pt['actions'])
        assert row['events'] == digest_json(pt['events']) and row['placements'] == pt['placements']
        assert row['stats']['near_score_times'] == pt['counted_times']
        assert row['contacts'] == sum(e['kind'] == 'contact' for e in pt['events'])
        assert row['adjudication']['closing'] == pt['closing_count']
    assert r['stretches'] == [len(pt['counted_times']) for pt in game['points']]
    assert r['answered'] == sum(row['stats']['answered'] for row in r['points'])
    assert r['controls'] == sum(row['controls'] for row in r['points'])
    return r


def regeneration(path, game, source):
    replay = _read(path)
    assert replay['script'] == _hash(Path(prefix.__file__))
    assert all(replay[k] == game[k] for k in ('protocol', 'index', 'role', 'before'))
    assert replay['source'] == _hash(source)
    for i, row in enumerate(replay['points']):
        point = game['points'][i]
        assert row['actions'] == digest_json(point['actions'][:row['controls']])
        assert row['events'] == digest_json(point['events'][:row['event_count']])
        if row['end']:
            assert row['rgb'] == point['rgb']
    assert replay['controls'] == sum(row['controls'] for row in replay['points'])
    if game['returns'] == 0:
        assert replay['after'] == digest_json([game['end']['state'], game['registration']])
        assert replay['points'][-1]['reason'] == 'arm_fault'
    else:
        assert replay['points'][-1]['reason'] == 'first_return'
    return replay['controls']


def opening(game):
    prefix = []
    for pt in game['points']:
        for event in pt['events']:
            prefix.append(event)
            if event['kind'] == 'legal_return' and event['side'] == -1:
                return digest_json(prefix)
    raise ValueError('Expected a physical first delivery before an arm fault')


def angle_error(eye):
    """Score the recorded fit only after play, in the TT29 optical frame."""
    axes = np.diag([1., -1., -1.])
    installed = axes @ Rotation.from_rotvec(race.C.TURN, degrees=True).as_matrix() @ axes
    delta = np.asarray(eye['rotation']).T @ installed
    return float(np.degrees(Rotation.from_matrix(delta).magnitude()))


def verify(role, deck):
    motor = _read(race.live.player.DEFAULT)
    eye = _read(race.C.START)
    rows = []
    for i in range(race.N):
        source = race.path(role, i)
        game = _read(source)
        assert game['role'] == role and game['index'] == i and game['complete']
        assert game['protocol'] == _hash(race.PLAN)
        assert game['before'] == digest_json([motor['state'], eye])
        assert game['end']['rule'] == motor['rule']
        score = race.match.verify_stream(game, deck, i)
        state = game['end']['state']
        before = motor['state']
        changes = np.subtract(state['n'], before['n'])
        assert 0 <= changes[0] <= 1 and 0 <= changes[1] <= score
        assert state['a'][0][0] - before['a'][0][0] == 4*changes[0] + changes[1]
        assert state['lessons'][:len(before['lessons'])] == before['lessons']
        frames = sum((len(p['actions']) + 1)//2 for p in game['points'])
        registration = game['registration']
        assert 0 <= registration['count'] - eye['count'] <= frames
        assert len(registration['rows']) == min(512, registration['count'])
        if role == 'wrist':
            assert eye == registration
        file = race.ROOT/f'replay-{role}-{i:02}.json'
        replay = receipt(file, game, source)
        path = race.ROOT/f'prefix-{role}-{i:02}.json'
        replayed = regeneration(path, game, source)
        row = dict(assignment=deck['assessment'][i]['id'], exposure=deck['assessment'][i]['exposure'],
                   prefix=_hash(path), regenerated=replayed,
                   source=_hash(source), replay=_hash(file), returns=score, points=replay['stretches'],
                   opening_events=opening(game), end_degrees=angle_error(registration),
                   feeds=[p['card']['id'] for p in game['points']],
                   reasons=[p['reason'] for p in game['points']],
                   answers=replay['answered'], controls=replay['controls'],
                   contacts=sum(p['contacts'] for p in replay['points']),
                   seconds=sum(p['seconds'] for p in replay['points']), frames=frames,
                   timing_counts=state['n'], routing_examples=len(state['lessons']),
                   calibration_pairs=registration['count'],
                   before=game['before'], after=digest_json([state, registration]))
        if role == 'online' and i == 0:
            mount = race.ROOT/'fixture.json'
            info = _read(mount)
            assert info['script'] == _hash(Path(fixture.__file__))
            assert info['source'] == _hash(source) and info['protocol'] == game['protocol']
            assert [r['launch'] for r in info['resets']] == row['feeds']
            row['fixture'] = _hash(mount)
            f = race.ROOT/'cad-online-00.json'
            cad = receipt(f, game, source)
            for p, q in zip(replay['points'], cad['points'], strict=True):
                assert p == {k: q[k] for k in p}
            assert cad['minimum_m'] == min(p['minimum_m'] for p in cad['points']) > 0
            assert cad['samples'] == sum(p['samples'] for p in cad['points'])
            row['cad'] = dict(sha256=_hash(f), samples=cad['samples'], minimum_m=cad['minimum_m'])
        rows.append(row)
        motor, eye = game['end'], registration
    scores = [r['returns'] for r in rows]
    return dict(scores=scores, total=sum(scores), median=median(scores), zeros=scores.count(0),
                longest_point=max(max(r['points']) for r in rows), games=rows,
                **{k: sum(r[k] for r in rows) for k in ('controls', 'contacts', 'answers', 'seconds', 'regenerated')})


def review():
    p = _read(race.PLAN)
    assert all(_hash(Path(k)) == v for k, v in p['pins'].items())
    results = {role: verify(role, p['deck']) for role in ROLES}
    assert results['wrist']['games'][0]['before'] == results['online']['games'][0]['before']
    for first, second in zip(results['wrist']['games'], results['online']['games'], strict=True):
        assert first['assignment'] == second['assignment']
        assert first['opening_events'] == second['opening_events']
    return dict(protocol=_hash(race.PLAN), script=_hash(Path(__file__)),
                prior_degrees=angle_error(_read(race.C.START)),
                results=results, omitted=[r for r in p['roles'] if r not in ROLES])


if __name__ == '__main__':
    data = review()
    _write(race.ROOT/'paired.json', data)
    for role, result in data['results'].items():
        print(role, {k: v for k, v in result.items() if k != 'games'})
