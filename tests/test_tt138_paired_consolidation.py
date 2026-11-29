import numpy as np

from scripts.experimental import tt138_paired_consolidation as study


def test_two_release_support_and_negative_veto():
    bank = study.Vouchers.__new__(study.Vouchers)
    bank.states = np.array([[.12], [.13], [.19], [.50]])
    bank.sign = np.array([1, 1, 1, -1])
    bank.release = np.array([3, 3, 4, 6])
    assert bank.qualify(np.array([0.]))[0] == 0
    assert bank.qualify(np.array([0.]), exclude=4)[0] is None
    bank.states[-1] = -.15
    assert bank.qualify(np.array([0.]))[1] == 'paired unfavorable context nearby'


def test_abstention_and_one_slot_budget_are_literal():
    slate = [(np.full((21, 6), j/8), False) for j in range(7)]
    q, lo, hi = np.zeros(6), np.full(6, -1.), np.ones(6)
    assert study.substitute(slate, None, q, lo, hi, 7) is slate
    assert study.substitute(slate, slate[-1][0], q, lo, hi, 7) is slate
    updated = study.substitute(slate, np.full((21, 6), 1.8), q, lo, hi, 7)
    assert all(a is b for a,b in zip(updated[:6], slate[:6], strict=True))
    np.testing.assert_array_equal(updated[-1][0], np.ones((21,6)))


def test_physical_crossmatch_disjoint_and_screen_closed():
    plan = study.checked()
    assert {p['id'] for p in plan['pairs']}.isdisjoint(c['id'] for c in plan['held'])
    observations = study._read(study.ROOT / 'sensors.json')
    assert observations['bank'] == study._hash(study.BANK)
    output = study._read(study.PROBE)
    assert output['favorable'] == 1 and output['unfavorable'] == 2 and not output['advances']
    parity = study._read(study.ROOT / 'behavioral-parity.json')
    assert parity['attempts'] == 25 and parity['abstaining_identity'] == 21
