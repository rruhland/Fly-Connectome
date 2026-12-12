from dataclasses import replace
import json

from scripts.experimental import tt1465_competence_transfer as experiment


def test_single_history_uses_only_chosen_feedback():
    counts = (0, 0, 0, 0)
    assert experiment.greedy(counts) == 0
    assert experiment.greedy(experiment.update(counts, 0, False)) == 1
    assert experiment.greedy(experiment.update(counts, 0, True)) == 0
    assert experiment.greedy(experiment.update(counts, 1, True)) == 1


def test_exact_exploration_and_independent_states():
    row = experiment.pairs.Pair('', 0, 0, 0, None, (False, True))
    # A practice fault on the old arm or a win on the block both favor the block.
    assert experiment.replay([row], [row], [True, True]) == [(.875, .875)]
    assert experiment.replay([row], [row], [True, False]) == [(.125, .125)]
    assert experiment.replay([row], [row], [True, True], carry=False) == [(.125, .125)]
    # Here only practice's 1/4 random block makes the block preferable.
    both = replace(row, awards=(True, True))
    assert experiment.replay([both], [row], [False, False]) == [(.3125, .3125)]
    assert experiment.replay([], [row, row], [True, True], learn=False) == [(.125, .125)] * 2


def test_signed_archive_and_summary():
    report = experiment.report()
    assert report == json.loads(experiment.OUTPUT.read_text())
    assert report['n_train'] == 11
    rows = report['rows']
    assert len(rows) == 25
    assert {r['launch'] for r in rows[:11]}.isdisjoint(r['launch'] for r in rows[11:])
    assert all(min(r['tt905_wins'], r['tt905_tt994_wins']) >= 3 for r in rows)
    assert sum(any(r['awards']) for r in rows[11:]) == 5
    assert report['results']['competence']['mapped']['scores'] == [2, 3, 5]
    assert report['results']['speed']['mapped']['scores'] == [2, 3, 5]
