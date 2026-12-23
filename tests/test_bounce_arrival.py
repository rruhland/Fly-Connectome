"""Desk 19 uses only completed idle reads. All timing tests use a virtual clock."""
from types import SimpleNamespace

import numpy as np
import pytest

from scripts.bouncing.arrival_replay import compare
from scripts.bouncing.arrival_score import jittered
from scripts.bouncing.onset_controls import controls
from scripts.bouncing.ready import Ready
from scripts.continual.bounce_arrival import arrival


def history(period=.048):
    return [[1+i*period,1+i*period+.005,True] for i in range(9)]


def test_align_reads_to_processing_and_split_slow_periods():
    slow = history()
    now = slow[-1][1]
    gap = arrival(now,slow)
    assert gap==pytest.approx(.027)
    assert arrival(now+gap,slow)==pytest.approx(.027)
    fast = history(.032)
    assert arrival(fast[-1][1],fast)==pytest.approx(.038)
    assert arrival(fast[-1][1]+.006,fast)==pytest.approx(.032)
    assert arrival(now+.047,slow)==pytest.approx(.022)


def test_irregular_old_remote_future_and_unfinished_frames_fall_back():
    samples = history()
    now = samples[-1][1]
    assert arrival(now,samples[-4:]) is None
    assert arrival(now+.09,samples) is None
    assert arrival(now-.001,samples) is None
    for invalid in ([1.33,1.35,False],[1.33,now+.1,True],[1.33,1.32,True],[np.nan,1.35,True]):
        assert arrival(now,samples[:-2]+[invalid,samples[-1]]) is None
    noisy = history()
    for i in range(1,9,2):
        noisy[i][0] += .004
        noisy[i][1] += .004
    assert arrival(now,noisy) is None
    assert arrival(now,noisy,regular=False) is not None


@pytest.mark.parametrize("wrote,active,duration,expected",[
    (False,None,.010,.027),(True,None,.010,1/30),(False,1.,.010,1/30),
    (False,None,.019,1/30)])
def test_only_idle_readback_changes_cadence(wrote,active,duration,expected):
    frames = SimpleNamespace(processing=history())
    sampled = frames.processing[-1][1]
    start = sampled-duration
    row = dict(start=start,sampled=sampled,wrote=wrote)
    trial = SimpleNamespace(active=active,frames=frames,session=SimpleNamespace(log=[row]))

    class Virtual:
        now = start
        def is_set(self):
            return False
        def wait(self,sec):
            self.now += sec
        def read(self):
            rows = [dict(mode="auto",fast=False,stamp=self.now)]
            return dict(table=rows,arm=rows)

    feed = Virtual()
    ready = Ready(None,None,None,None,None,feed,feed,None,None,clock=lambda:feed.now)
    loop = ready.windows(trial)
    assert next(loop)[1]==pytest.approx(start+.05)
    feed.now = sampled
    assert next(loop)[1]==pytest.approx(start+expected+.05)
    assert ("idle_interval_ms" in row)==(expected!=1/30)
    trial.active = feed.now
    next(loop)
    assert feed.now==pytest.approx(start+expected+1/30)


def test_simulated_clock_is_independent_and_repeatable():
    a,b = jittered(30,41)
    np.testing.assert_array_equal(a,jittered(30,41)[0])
    assert a[0]!=b[0]
    assert np.diff(a).min()>.015 and np.diff(a).max()>.055


def test_virtual_exchange_does_not_trigger_on_a_steady_ball():
    for case in ("hold","fall"):
        data = controls(118505,case)
        rows = compare(data,[405,375,82],np.array([.0095,.0115]),88,0.,1.95,["regular","prior"])
        for stamp,gaps in rows.values():
            assert min(gaps)>=.016 and max(gaps)<=.055
            if case=="hold":
                assert stamp is None
            else:
                assert 1.<stamp<1.2
