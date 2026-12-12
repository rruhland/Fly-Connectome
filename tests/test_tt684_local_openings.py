import numpy as np
import pytest
from scripts.experimental import tt684_local_openings as T


def test_zero_request_is_exact_and_outside_request_is_blocked():
    c = dict(seed=42,reply_seed=24,exposure="compact")
    np.testing.assert_array_equal(T.variation(c,np.zeros(4)),T.V.DRAW(c,0))
    with pytest.raises(ValueError):
        T.variation(c,np.ones(4)*10.)


def test_missing_opening_is_not_a_fault():
    result = T.describe(dict(events=[],closing_count=0),None)
    assert result==dict(status="absent")
