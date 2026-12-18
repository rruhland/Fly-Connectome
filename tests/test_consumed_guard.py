import pytest
from scripts.continual.consumed_guard_score import example, suite, shadow, job


def test_future_packet_cannot_justify_current_write():
    assert example(suite.job.check)['first']==10
    result = example()
    assert result['stop']==10 and result['reason']=='stale_at_use'
    assert result['seen']==result['steps']==list(range(10))
    assert result['moves']==0


def test_age_boundary_and_current_observation():
    stamp = shadow.clock(10)-job.guard.MAX_AGE
    assert example(stamp=stamp)['stop']==10
    assert example(stamp=stamp+1)['first']==10
    assert example(current=True)['first']==10


def test_arrival_alone_cannot_allow_startup_move():
    # Tick 6 is 100ms, so adjust the first packet completion to before tick 6.
    def early(data,pending,*args,**kwargs):
        _,stamp,x = pending[8]
        pending[8] = (95_000_000,stamp,x)
        return job.check(data,pending,*args,**kwargs)
    with pytest.raises(ValueError,match='movement proposal'):
        example(early,move=6)
