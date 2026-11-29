from scripts.experimental import tt124_contact_curriculum as curriculum
from scripts.experimental import tt124_regulation_games as games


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
