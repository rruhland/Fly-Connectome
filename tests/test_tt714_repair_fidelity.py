import numpy as np

from scripts.experimental import tt714_repair_fidelity as T


def test_each_informative_receipt_has_equal_weight():
    ok = np.array([[True, True, False], [False, True, False], [True, True, True]])
    cost = np.array([[1., 2., 3.], [1., 1., 1.], [2., 2., 2.]])
    stats = T.summarize(ok, np.stack([cost, ok], axis=2))
    assert stats['mixed'] == 2
    assert stats['rank'] == .75
    assert stats['saves'] == 1 and stats['losses'] == 0
    assert stats['tp'] == stats['tn'] == 1.


def test_no_nominally_legal_option_defaults_to_prior():
    ok = np.array([[False, True], [True, False]])
    grade = np.zeros((2, 2, 2))
    grade[:, 0, 0] = 100.
    stats = T.summarize(ok, grade)
    assert stats['chosen'] == [0, 0]
    assert stats['saves'] == stats['losses'] == 0 and not stats['advance']
