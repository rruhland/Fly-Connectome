import numpy as np
import pytest

from scripts.continual import early_recovery as study
from scripts.continual.response_screen import read


def test_pulse_never_changes_an_earlier_command():
    tape = np.random.default_rng(5).uniform(-.8, .8, (40, 5))
    for lead in range(3, 9):
        moves = study.interventions(tape, lead)
        assert moves.shape == (61, 40, 5)
        np.testing.assert_array_equal(moves[0], tape)
        for i, start in enumerate([8-lead, 8, 14]):
            for j, (axis, amount) in enumerate(study.ACTIONS):
                expected = tape.copy()
                v = expected[start:start+3, axis]
                v[:] = np.clip(v + amount, -.8, .8)
                np.testing.assert_array_equal(moves[1+i*20+j], expected)
    with pytest.raises(AssertionError):
        study.interventions(tape, 9)


def test_protocol_and_receipts():
    report = study.analyze()
    assert report == read(study.ROOT/'results.json')
    rows, paid, stable, changed = study.load()
    assert np.all(~stable | paid)
    assert np.all(~changed[:, 0])
    assert len({row['prefix'] for row in rows}) == 61
    assert report['maximum_error'] < 1e-7
    for i, row in enumerate(rows):
        p = read(study.Path(row['file']))['points'][row['point']]
        window = p['windows'][row['leg']]
        assert study.cue(window['pre']) == row['cue_lead']
        assert p['card']['id'] == row['launch']
        assert paid[i, 0] == p['credit'][row['leg']]['legal']
    assert report['timing']['early']['panels']['later_panels']['losses'] == 22


def test_no_action_wins_a_tie():
    x = np.ones((4, 61), dtype=bool)
    assert study.fixed(x, x, [0, 1, 2]) == 0
    x[0, 0] = False
    assert study.fixed(x, x, [0, 1, 2]) == 1


def test_flags_join_unchanged_launch_and_leg():
    flags = study.flagged()
    assert flags == read(study.ROOT/'overlap.json')
    assert len(flags) == 5
    assert all(not any(r['paired_actions']) for r in flags if not r['legal'])


def test_contact_strata_count_distinct_losses_across_timings():
    groups = study.analyze()['exploratory_contact']
    assert [sum(g[field] for g in groups.values())
            for field in ('losses', 'nominal', 'paired')] == [22, 7, 3]
    assert groups['nonpositive']['paired'] == groups['slow']['paired'] == 0
