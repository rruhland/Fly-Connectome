import numpy as np
import pytest

from scripts.experimental import tt1011_opposite_credit as P
from scripts.experimental import tt1012_mixed_pairs as M


def test_pair_is_chosen_before_observation():
    acts = np.vstack([np.eye(2), -np.eye(2)])
    x = np.ones(1)
    train = [P.Row(0, 'earlier', x, False, np.array([0, 0, 0, 1]))]
    target = [P.Row(1, 'later', x, False, np.array(y)) for y in ([1,0,1,0], [0,1,0,1])]
    for row in target:
        step, = P.stream(acts, train, [row], 'carry')
        assert step['a'] == 3 and step['use']


def test_launch_overlap_rejected():
    row = P.Row(0, 'same', np.ones(1), True, np.array([0, 1]))
    with pytest.raises(AssertionError):
        P.score(np.array([[1.], [-1.]]), [row], [row])


def test_mixed_pairs_checkpoint():
    outcome = M._read(M.ROOT/'summary.json')
    assert outcome['protocol'] == M._hash(M.PLAN)
    assert outcome['details']['low']['same_as_tt959'] == 13
    assert outcome['details']['speed']['observed'] == 14
