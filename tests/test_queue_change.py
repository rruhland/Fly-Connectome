from unittest.mock import patch
import pytest
from scripts.continual import queue_change as stream, queue_change_score as measure


def test_queue_changes_at_game_boundaries():
    r = stream.Rally.__new__(stream.Rally)
    r.schedules = iter(stream.SCHEDULE)
    with patch.object(stream.timed.Rally,'begin'):
        for pair in stream.SCHEDULE:
            r.begin(1)
            assert (r.channel.vision,r.channel.actuation)==pair
            assert r.channel.tick==0 and r.channel.accepted is None
        with pytest.raises(StopIteration):
            r.begin(-1)


def test_score_at_switch_counts_first_game_only():
    blocks = measure.segments(list(range(8)),stream.SCHEDULE)
    assert blocks==dict(totals=[1,5,9,13],transitions=[2,4,6],initial=[0,2,4,6])
    assert measure.segments([1,4],[(1,0),(1,0)])['transitions']==[]
