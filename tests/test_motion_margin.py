import pytest
from scripts.continual.motion_margin import timing


def sample(t, c):
    return dict(ns=t, counts=[c]*5)


def test_first_change_requires_more_than_baseline_and_wraps():
    still = [sample(i,0) for i in range(5)]
    active = [sample(0,4094), sample(1,0), sample(2,2), sample(3,4093), sample(4,10)]
    result = timing(active, still, 1, 4)
    assert result['threshold'] == 3 and result['detected']
    assert result['latency_ns'] == 2 and result['lead_ns'] == 1
    assert not timing(active, still, 1, 3)['detected']


def test_no_observation_is_inconclusive():
    assert timing([sample(0,0)], [sample(0,0)], 0, 5)['available'] == 0
    with pytest.raises(ValueError):
        timing([sample(0,0)], [sample(1,0)], 1, 5)
    with pytest.raises(ValueError):
        timing([sample(0,4096)], [sample(0,0)], 1, 5)
