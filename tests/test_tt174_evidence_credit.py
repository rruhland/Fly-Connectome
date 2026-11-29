import numpy as np

from scripts.experimental import tt174_evidence_credit as model


def test_local_evidence_is_zero_with_only_distant_misses():
    states = [np.array([0.0])] * 16 + [np.array([5.0])] * 8
    risks = model.m.Risks(states, [0] * 16 + [1] * 8)
    p, floor, evidence = model.support(risks, np.array([0.0]))
    assert p == floor and evidence == 0
    assert np.isclose(p, risks.probability(np.array([0.0])))
    assert model.support(risks, np.array([5.0]))[2] == 8.0


def test_both_schedules_spend_exactly_one_retention_per_four_payments():
    for mode in ("evidence", "blind"):
        budget = model.Budget(mode)
        blocks = [[0.0, 0.0, 0.0, 0.0], [0.8] * 4, [0.0, 0.7, 0.6, 0.5]]
        used = [[budget.take(x) for x in block] for block in blocks]
        assert all(sum(b) == 1 for b in used)
        if mode == "evidence":
            assert [row.index(True) for row in used] == [3, 0, 1]
