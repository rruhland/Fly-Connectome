import numpy as np
from scripts.experimental.tt110_retain_repairs import contexts, crossing, select


def approach(tick, side):
    return [
        {"tick": tick, "p": [side, -1.00, 0.98]},
        {"tick": tick + 4, "p": [side + 0.02, -1.20, 0.99]},
    ]


def test_identify_distinct_success_and_terminal_mistake_from_public_signals():
    notes = approach(80, 0.21) + approach(160, -0.15)
    row = dict(
        searches=notes,
        events=[
            dict(kind="legal_return", side=1, step=24),
            dict(kind="legal_return", side=-1, step=73),
            dict(kind="legal_return", side=1, step=118),
            dict(kind="legal_return", side=-1, step=158),
            dict(kind="point"),
        ],
        score=dict(learner=1),
    )
    paid, miss = contexts(row)
    np.testing.assert_allclose(paid[1], [0.22, 0.985, 0.3, -3, 0.15])
    np.testing.assert_allclose(miss, [-0.14, 0.985, 0.3, -3, 0.15])
    assert crossing([notes[0], notes[-1]]) is None


def test_carry_a_whole_prior_failure_repair_only_after_independent_evidence():
    earlier = np.zeros(5)
    paid = {
        1: earlier.copy(),
        2: earlier + 0.001,
        3: np.array([1.0, 0.0, 0.0, 0.0, 0.0]),
    }
    assert select(paid, []) == []
    assert select(paid, [earlier.tolist()]) == [1]
