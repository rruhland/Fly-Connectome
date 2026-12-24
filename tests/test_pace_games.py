import numpy as np

from scripts.continual import measured_approach as measured, pace_credit as credit, pace_games_score as score
from scripts.continual.pace_games_score import train, ROLES, proof, run


def test_each_rate_is_predicted_from_previous_examples():
    d = train.load(credit.ROOT/'results.json.gz', set())
    bank, _, _ = train.training(set())
    practice = run.practice(train.load(run.PRACTICE, set())['games'], bank)
    assert len(practice) == 159
    for name, p in d['predictions'].items():
        games = train.load(proof.play(ROLES.index(name)), set())['games']
        assert credit.compare(games, practice, bank, name) == p
        scores = p['summary']['all']
        assert scores['carry']['error'] < min(scores[k]['error'] for k in ('cold', 'fixed'))


def test_immediate_losses_and_encoder_changes_are_paired():
    results = train.load(credit.ROOT/'results.json.gz', set())
    games = [train.load(proof.play(i), set())['games'] for i in range(4)]
    for role, compare in zip(ROLES[1:], games[1:], strict=True):
        paired = credit.immediate(games[0], compare)
        assert paired == results['credit'][role]
        assert paired['identical'] == 1 and paired['matched'] == 23
        assert paired['wins'] == paired['losses'] == 0
    recorded = train.load(measured.ROOT/'results.json', set())
    rows = [measured.measure(a, b, r) for a, b, r in zip(games[0], games[1],
            results['credit']['original']['rows'], strict=True) if not r['same']]
    assert measured.aggregate(rows) == recorded['summary']
    assert all(r['carry']['jerk'] < r['original']['jerk'] for r in rows)
    assert recorded['groups'] == {k: measured.groups(g) for k, g in zip(ROLES, games, strict=True)}


def test_full_results_have_native_proofs_and_complete_scores():
    result = train.load(score.ROOT/'results.json', set())
    games = {k: train.load(proof.play(i), set())['games'] for i, k in enumerate(ROLES)}
    n, steps, _ = score.verify(games, set())
    assert (n, steps) == (result['unique'], result['steps'])
    for k, gs in games.items():
        stats = result['stats'][k]
        assert stats['scores'] == [g['returns'] for g in gs]
        assert len(gs) == stats['complete'] == 24
        assert stats['median'] == np.median(stats['scores'])
        assert stats['zeros'] == 1
    assert score.effects(result['stats'], games) == result['comparisons']
    assert not result['comparisons']['original']['passed']
