import numpy as np

from scripts.experimental.tt198_reused_motion_credit import Uses, signature


def test_causal_credit_can_admit_or_demote_only_an_observed_motion():
    options = [(np.full((21, 6), i, dtype=float), True) for i in range(11)]
    key = np.zeros(3)
    uses = Uses()
    assert uses.select(options, key, 7)[0] == list(range(7))
    uses.add(dict(motion=signature(options[8][0]), query=key, paid=True))
    assert uses.select(options, key, 7)[0] == [0, 1, 2, 3, 4, 5, 8]
    uses.add(dict(motion=signature(options[2][0]), query=key, paid=False))
    uses.add(dict(motion=signature(options[0][0]), query=key, paid=False))
    assert uses.select(options, key, 7)[0][:2] == [0, 1]
    assert uses.select(options, key + 9, 7)[0] == list(range(7))
    # Byte-identical data in an uncredited demonstration is not an online root.
    options[8] = options[8][0], False
    assert 8 not in uses.select(options, key, 7)[0]
