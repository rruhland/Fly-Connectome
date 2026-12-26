import pytest

from scripts.continual.flight_exchange_score import changes, run, summarize


def test_only_consecutive_powered_contacts_after_the_first():
    z = [[0., .02, .01, .20], [.051, .045, .01, .30], [.050, .05, .03, .45], [.10, .08, .04, .60]]
    assert run([], 1.) == 0
    assert run(z, 1.) == 1
    assert run(z, .30) == run(z, 1., 46) == 0
    assert run([*z[:2], z[3]], .61) == 2


def test_stationary_reference_and_unactivated_rows_are_counted():
    slow = [[0., .07, 0., .2], [0., .04, 0., .4]]
    moves = [slow[0], [.06, .042, .03, .4]]
    record = dict(impacts=moves, stationary=slow, hits=[0, 0], ordinary=[2, 2])
    passive = dict(record, impacts=slow)
    rows = [dict(deadline=.60, records=dict(both=x)) for x in (record, passive)]
    s = summarize(rows, 'both')
    assert s['ordinary'] == s['stationary'] == 4
    assert s['runs'] == [0, 0] and s['thresholds'] == [1, 1, 0, 0, 0]
    record['hits'][0] = 1
    with pytest.raises(AssertionError):
        summarize(rows, 'both')


def test_a_same_total_does_not_mask_a_displaced_hit():
    assert changes([3, 7], dict(runs=[1, 0]), dict(runs=[0, 1])) == {'3':[1, 0], '7':[0, 1]}
