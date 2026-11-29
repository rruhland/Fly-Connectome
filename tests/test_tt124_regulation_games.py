from pathlib import Path

import numpy as np

from scripts.experimental import tt124_contact_curriculum as curriculum
from scripts.experimental import tt124_regulation_games as games
from scripts.experimental import tt124_regulation_season as continuation


def test_compare_requires_the_same_physical_contact_and_bounce():
    base = dict(leg=0, far_contact={'time': .24}, near_bounce={'time': .46}, near_landed=False)
    relay = lambda offer: {'placements': {'delivered': [offer]}}
    assert games.compare(relay(base), relay(dict(base, near_landed=True))) == {
        'identical_offers': 1, 'changes': [{'leg': 0, 'stock': False, 'regulation': True}]}
    assert not games.compare(relay(base), relay(dict(base, near_bounce={'time': .60})))['identical_offers']


def test_saved_whole_games_use_one_fixed_release_and_live_learning():
    plan, result = map(curriculum._read, (games.PLAN, games.OUT))
    assert result['complete'] and len(result['rows']) == games.COUNT
    assert [r['card'] for r in result['rows']] == plan['cards']
    ids = {r['id'] for r in plan['cards']}
    assert len(ids) == games.COUNT and not ids.intersection(plan['excluded'])
    for index, pair in enumerate(result['rows']):
        card = pair['card']
        stocks, treatment = [pair['arms'][mode] for mode in games.MODES]
        assert stocks['shot'] == treatment['shot']
        for mode, point in pair['arms'].items():
            assert point['events'][-1]['kind'] == 'point'
            assert point['score']['learner'] == sum(r['near_landed'] for r in point['placements']['delivered'])
            assert not index or result['rows'][index - 1]['arms'][mode]['memory']['after'] == point['memory']['before']
            for leg, request in enumerate(point['placements']['requested']):
                assert request['target'] == list(curriculum.draw(card, leg, 'random', None)[0])
    assert result['summary'] == games.tally(result['rows'])


def test_fixed_full_course_and_training_sources_do_not_overlap_transfer():
    assigned = curriculum._read(continuation.PLAN)
    ordinary = curriculum._read(curriculum.FRESH_PLAN)
    start = curriculum._read(continuation.START)
    assert assigned['assignment'] == [121, 192]
    assert assigned['cards'] == ordinary['practice'][120:192]
    assert assigned['carry_weights'] == start['checkpoint_sha256'] == curriculum._hash(continuation.WEIGHTS)
    with np.load(continuation.WEIGHTS) as file:
        assert int(file['serial']) == assigned['carry_serial'] == 321
    held = curriculum._read(Path('artifacts/tt123_continual_transfer/protocol.json'))['assessment']
    assert {c['id'] for c in held}.isdisjoint(c['id'] for c in ordinary['practice'])
    all_ids = {c['id'] for c in assigned['cards']}
    assert all_ids - set(assigned['untouched_in_tt124']) == set(assigned['release_overlap']) == {6765}


def test_actual_retained_credit_uses_legal_issued_approaches_only():
    def delivery(far, near, legal):
        return dict(far_contact=dict(step=far), near_contact=dict(step=near), near_landed=legal)
    tapes = [dict(expanded=[dict(tick=12, issued=True), dict(tick=45, issued=False), dict(tick=64, issued=True)],
                  placements=dict(delivered=[delivery(5, 20, True), delivery(40, 57, True), delivery(60, 81, False)]),
                  score=dict(learner=2))]
    tags = ["('live', 322, 1)", "('live', 322, 1)", "('live', 322, 2)", "('live', 318, 1)"]
    result = continuation.retained_credit(tapes, tags, 321)
    assert result['archive_slots'] == 4 and result['new_fragment_slots'] == 3
    assert result['issued_during_achieved_approach_episodes_retained'] == 1
    assert result['issued_during_achieved_approach_fragment_slots'] == 2


def test_portable_bank_matches_genuine_final_issued_learning():
    manifest = curriculum._read(continuation.PORTABLE)
    stored = continuation.PORTABLE.with_suffix('.npz')
    receipt = curriculum._read(continuation.OUT)
    assert receipt['complete'] and len(receipt['rows']) == 72
    assert curriculum._hash(continuation.OUT) == manifest['course']
    assert manifest['checkpoint_sha256'] == receipt['rows'][-1]['checkpoint_sha256'] == curriculum._hash(stored)
    assert manifest['rows'][-1]['memory']['after'] == receipt['rows'][-1]['memory']['after']
    with np.load(stored) as weights:
        assert int(weights['serial']) == manifest['serial'] == 393
        assert continuation.retained_credit(receipt['rows'], weights['tags'], 321) == manifest['retained_credit']
