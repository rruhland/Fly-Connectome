"""CL1790. Physical evidence must agree exactly even on reused trajectories."""
from copy import deepcopy
import gzip
import json

import pytest

from scripts.continual import fresh_effort_witness as checker


@pytest.fixture
def game():
    p = dict(point_index=0, actions=[[.2, 0., 0., 0., 0., 0.]],
             obs=[[False, None, [0.]*5, [.1]*5]], times=[[30, 1]], shot={'id': 9}, card={'id': 9},
             events=[dict(kind='legal_return', side=1, time=.1), dict(kind='legal_return', side=-1, time=.2)],
             placements={'test': [[1, 2]]}, opening_count=0, closing_count=0, offers=1,
             counted_times=[], terminal={'winner': -1}, reason='arm_fault')
    return dict(points=[p], returns=0, requests=[{'weight': .2}], complete=True)


def synthetic_proof(g):
    p = g['points'][0]
    return [dict(steps=len(p['actions']), contacts=0, events=checker.fingerprint(p['events']),
                 placements=checker.fingerprint(p['placements']),
                 count=dict(reason=p['reason'], own_received_fault=True, opening=0, closing=0, unresolved=False))]


def test_identity_tracks_every_instruction_and_ready_state(game):
    entry = checker.inspect(game, [0.]*6)
    assert checker.inspect(game, [.001]*6)['key'] != entry['key']
    for part in ('shot', 'card', 'actions'):
        other = deepcopy(game)
        value = other['points'][0][part]
        if part == 'actions':
            value[0][1] = .1
        else:
            value['id'] += 1
        assert checker.inspect(other, [0.]*6)['key'] != entry['key']


def test_duplicate_requires_matching_transcript(game):
    copy = deepcopy(game)
    copy['requests'][0]['weight'] *= 2.
    copy['points'][0]['times'][0][0] += 1
    checker.duplicate(game, copy)
    changed = [deepcopy(copy) for _ in range(4)]
    changed[0]['points'][0]['obs'][0][2][1] = .001
    changed[1]['points'][0]['events'][0]['time'] = .103
    changed[2]['points'][0]['placements']['test'][0].append(3)
    changed[3]['points'][0]['terminal']['winner'] = 1
    for altered in changed:
        assert checker.inspect(game, [])['key'] == checker.inspect(altered, [])['key']
        with pytest.raises(AssertionError):
            checker.duplicate(game, altered)


def test_invalid_tape_or_incomplete_game_rejected(game):
    for position, value in ((0, .80001), (5, .01)):
        altered = deepcopy(game)
        altered['points'][0]['actions'][0][position] = value
        with pytest.raises(AssertionError):
            checker.inspect(altered, [])
    game['complete'] = False
    with pytest.raises(AssertionError):
        checker.inspect(game, [])


def test_referee_excludes_opening_and_needs_arm_fault(game):
    proof = synthetic_proof(game)
    checker.check_points(game, proof)
    for field, mismatch in [('closing_count', 1), ('opening_count', 1), ('offers', 0),
                            ('counted_times', [.1]), ('reason', 'opponent_miss')]:
        altered = deepcopy(game)
        altered['points'][0][field] = mismatch
        with pytest.raises(AssertionError):
            checker.check_points(altered, proof)
    proof[0]['count']['own_received_fault'] = False
    with pytest.raises(AssertionError):
        checker.check_points(game, proof)


def test_partner_miss_keeps_prior_award(game):
    first = deepcopy(game['points'][0])
    first.update(closing_count=1, counted_times=[.3], reason='opponent_miss', terminal={'winner': 1})
    first['events'].append(dict(kind='legal_return', side=1, time=.3))
    game['points'][0].update(point_index=1, opening_count=1, closing_count=1)
    game['points'].insert(0, first)
    game['returns'] = 1
    proofs = [synthetic_proof({'points': [p]})[0] for p in game['points']]
    proofs[0]['count'].update(closing=1, own_received_fault=False)
    proofs[1]['count'].update(opening=1, closing=1)
    checker.check_points(game, proofs)
    game['points'][1]['opening_count'] = 0
    with pytest.raises(AssertionError):
        checker.check_points(game, proofs)


def test_checkpoint_resumes_and_rejects_replaced_source(tmp_path, monkeypatch, game):
    monkeypatch.setattr(checker, 'STUDY', tmp_path)
    monkeypatch.setattr(checker, 'JOURNAL', tmp_path/'court.json')
    ready = [0.]*6
    document = dict(entries={}, verified={}, pins={str(checker.PLAN): checker.LOCK},
                    ready=checker.fingerprint(ready), complete=False)
    paths = []
    for role in checker.ROLES:
        source = tmp_path/f'{role}-0.json.gz'
        payload = dict(role=role, i=0, game=game, ready=ready, deck=checker.DECK, pins={'test': 'input'})
        source.write_bytes(gzip.compress(checker.canonical(payload), mtime=0))
        paths.append(str(source))
        obj, _, entry = checker.load(source)
        replay = synthetic_proof if role == checker.ROLES[0] else lambda _: pytest.fail('unexpected repeat')
        checker.add(document, str(source), obj, entry, replay)
        checker.save(document)
        document = json.loads(checker.JOURNAL.read_bytes())
        checker.validate(document, complete=False)
    assert checker.totals(document) == dict(files=3, games=1, points=1, aliases=2, steps=1, contacts=0, represented=3)
    assert set(document['entries']) == set(paths)
    with pytest.raises(AssertionError):
        checker.validate(document)
    payload['game']['requests'] = []
    source.write_bytes(gzip.compress(checker.canonical(payload), mtime=0))
    with pytest.raises(AssertionError):
        checker.validate(document, complete=False)


def test_recorded_files_and_court_proofs():
    document = json.loads(checker.JOURNAL.read_bytes())
    checker.validate(document)
    summary = checker.totals(document)
    assert summary == document['totals']
    assert summary['files'] == 72 and summary['games'] + summary['aliases'] == 72
    assert summary['represented'] >= summary['steps'] > 0


def test_new_write_needs_separate_verification_and_timeout_keeps_prior(game):
    document = dict(entries={}, verified={})

    def entry(g, source):
        return dict(checker.inspect(g, [0.]*6), source=source)

    def interrupted(g):
        raise TimeoutError

    checker.add(document, 'a', game, entry(game, 'first'), synthetic_proof)
    prior = deepcopy(document)
    other = deepcopy(game)
    other['points'][0]['actions'][0][2] = .003
    with pytest.raises(TimeoutError):
        checker.add(document, 'b', other, entry(other, 'second'), interrupted)
    assert document == prior
    checker.add(document, 'b', other, entry(other, 'second'), synthetic_proof)
    assert len(document['verified']) == 2
    assert document['entries']['a']['key'] != document['entries']['b']['key']


def test_altered_event_placement_and_contact_proofs_rejected(game):
    for field, changed in [('events', 'a'*64), ('placements', 'b'*64), ('contacts', 1), ('steps', 2)]:
        proof = synthetic_proof(game)
        proof[0][field] = changed
        with pytest.raises(AssertionError):
            checker.check_points(game, proof)


def test_optical_counter_cannot_hide_changed_physics(game):
    a, b = deepcopy(game), deepcopy(game)
    a['history'], b['history'] = 1, 2
    checker.duplicate(a, b)
    b['points'][0]['history'] = 2
    with pytest.raises(AssertionError):
        checker.duplicate(a, b)


def test_recorded_initial_checkpoint_reproduced():
    first = checker.ROOT/'initial.json'
    old_script = checker.ROOT/'initial.py.txt'
    assert checker.digest(first) == 'e126392929a406f2bbd5340a2a09bd297b9514a336c3fc17973bc536ae3b7ead'
    initial = json.loads(first.read_bytes())
    final = json.loads(checker.JOURNAL.read_bytes())
    for name, h in initial['pins'].items():
        path = old_script if name == 'scripts/continual/fresh_effort_witness.py' else name
        assert checker.digest(path) == h
    assert not initial['complete'] and len(initial['entries']) == 25
    assert initial['ready'] == final['ready']
    for source, record in initial['entries'].items():
        original, _, current = checker.load(source)
        legacy = {k: v for k, v in original.items() if k not in ('requests', 'points')}
        legacy['points'] = [{k: v for k, v in p.items() if k != 'times'} for p in original['points']]
        assert record == dict(current, transcript=checker.fingerprint(legacy))
        assert current == final['entries'][source]
        key = record['key']
        assert initial['verified'][key]['points'] == final['verified'][key]['points']
    a, b = [checker.load(checker.STUDY/f'{role}-8.json.gz')[0] for role in ('original', 'update')]
    assert (a['history'], b['history']) == (59, 69)
    checker.duplicate(a, b)
