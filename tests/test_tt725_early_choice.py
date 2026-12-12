import numpy as np

from scripts.experimental import tt725_early_choice as T


def test_policy_defaults_to_base_without_lessons():
    tree = T.learn(np.empty((0, 2)), np.empty((0, 17, 3)))
    assert T.choose(tree, np.array([2., -1.])) == 0


def test_split_trains_on_paired_advantage():
    z = np.zeros((16, 2, 3))
    z[:8, 0, 1] = 1
    z[8:, 1, 1] = 1
    x = np.arange(16).reshape(16, 1)
    tree = T.learn(x, z)
    assert tree['threshold'] == 7.5 and tree['actions'] == [0, 1]
    assert T.learn(x, z, True)['actions'] == [0, 0]


def test_only_first_cue_is_read():
    first = dict(x=[.1,-.55,1.01,.3,-3.7,-2.4], q=np.zeros(6))
    x = T.inputs([None]*14+[first, None])
    np.testing.assert_array_equal(x, T.inputs([None]*14+[first]))
    assert len(x) == len(T.NAMES)
