"""CL1502 roster and scoring invariants."""
import numpy as np

from scripts.continual import release_learning as run


def test_crossing_and_restoration():
    assert len(set((run.style(g, 0), run.level(g, 0)) for g in range(4))) == 4
    for g in range(4):
        keys = [(run.style(g, j), run.level(g, j)) for j in run.OFFERS]
        assert keys[0] == keys[4] and keys[5] == ('held', None)
        assert len(set(keys[:4])) == 4
        for j in range(4):
            assert (keys[j][0] != keys[j+1][0]) == (j % 2 == 0)
            assert (keys[j][1] != keys[j+1][1]) == (j % 2 == 1)


def test_physics_is_paired_by_seed():
    for g in range(4):
        for j in run.OFFERS[:-1]:
            seed = run.FIRST + 9*g + j
            v, w = run.launch(seed)
            assert (v < 0) == (w[0] < 0) == (g < 2)
            gentle = run.style(g, j) == 'gentle'
            assert .010 <= abs(v) <= .045 if gentle else .045 <= abs(v) <= .103
            assert abs(w[0]) <= 6 if gentle else 12 <= abs(w[0]) <= 35
            assert max(abs(w[1:])) <= (1 if gentle else 4)
            other, again = run.launch(seed)
            assert other == v
            np.testing.assert_array_equal(again, w)


def test_displaced_openings_separate_from_shorter_wins():
    from scripts.continual.release_learning_score import contrast
    rows = [dict(seed=i, g=i % 2, offer=i, online=dict(hits=a), frozen=dict(hits=b))
            for i, (a, b) in enumerate([(1, 1), (3, 0), (1, 3), (0, 1), (2, 1)])]
    result = contrast(rows)
    assert result['lost'] == [3] and result['recovered'] == [1]
    assert result['displaced'] == [2, 3] and result['gained'] == [1, 4]
    assert result['net'] == 1 and result['without_best'] == -1
    assert (result['release'], result['material'], result['restored']) == (2, -1, 1)


def test_contact_one_and_late_recovery_earn_no_credit():
    from scripts.continual.release_learning_score import grade
    high = {'speed': .051, 'rise': .045}
    slow = dict(high, speed=.050)
    row = dict(trace=[], contacts=[high, high, slow, high], local_body=[], level=.84, end='edge')
    assert grade(row)['thresholds'] == [1, 1, 1, 0, 0]
    assert grade(dict(row, contacts=[high]))['hits'] == 0
    hold = dict(row, level=None, contacts=[], trace=[dict(i=0, started=False, obs=dict(allowed=True))])
    assert grade(hold)['invalid']
