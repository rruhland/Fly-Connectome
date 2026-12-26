import json
import subprocess

import numpy as np

from scripts.continual import pitch_coast_score as check


def test_late_pitch_steps_keep_direction_until_stationary():
    v = np.arange(-8,9)
    first = check.slow(v)
    np.testing.assert_array_equal(check.slow(first),np.zeros_like(v))
    assert abs(first-v).max()==4 and np.min(first*v)==0
    script = """const {slow}=require('./scripts/continual/pitch_coast.cjs');
      console.log(JSON.stringify(slow(Array.from({length:17},(_,i)=>i-8))));"""
    observed = json.loads(subprocess.check_output(['node','-e',script],text=True))
    np.testing.assert_array_equal(observed,first)


def test_observation_does_not_trigger_on_missing_or_boundary_values():
    assert not check.outside(dict(samples=[None,dict(y=.076),dict(y=-.076)]))
    assert check.outside(dict(samples=[None,dict(y=-.0761),None]))
    assert check.outside(dict(samples=[dict(y=.08),dict(y=.07)]))


def test_stop_screen_rejects_displaced_wins_and_endpoint_ties():
    arm = dict(learner=dict(fast=1.),reset=dict(fast=2.))
    pair = dict(issued=arm,measured=arm,loss=[])
    assert check.judge(pair)
    assert not check.judge(dict(pair,loss=[42]))
    assert not check.judge(dict(pair,measured=dict(arm,learner=arm['reset'])))
