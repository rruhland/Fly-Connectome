"""Invariants for CL1465's offline batch and observed-lift timing."""
import math

import pytest

from scripts.continual import first_clearance as audit


def test_two_early_receipts_can_complete_a_batch():
    assert audit.batch_clock(100, 72, 78) == dict(
        read=100, receipt=78, close=78, poll=100-audit.STEP/2)
    assert audit.batch_clock(100, 92, 70)["poll"] == 100


def test_possible_extra_arrival_forbids_closure():
    # The next wrist frame is eligible even if delivered exactly at 100.
    assert audit.batch_clock(100, 72, 68)["close"] == 100
    assert audit.batch_clock(100, 68, 72)["close"] == 100
    for t in (101, float("nan")):
        with pytest.raises(ValueError):
            audit.batch_clock(100, t, 90)


def test_queue_waits_for_last_image_even_when_it_has_no_detection():
    early, late = dict(stamp=.067, ball=[1, 1, 1]), dict(stamp=.099, ball=None)
    frames = [dict(gate=dict(read=.1, stamp=.072), wrist=late)]
    assert audit.replay_queue(frames, [early, late], 4.81) == 1
    with pytest.raises(ValueError, match="Spacing"):
        audit.replay_queue(frames, [dict(early, stamp=.069), late], 4.81)


def test_earlier_motion_cannot_be_invented_across_a_gap():
    series = [(0, 10, 12., 1., True), (32, 42, None, None, False), (64, 74, 9., 1., True)]
    assert audit.cues(series)[0] == dict(motion=None, outline=None)
    with pytest.raises(ValueError):
        audit.cues([(10, 9, 12., 1., True)])


def test_motion_is_not_evidence_of_a_clear_outline_or_a_release():
    series = [(0, 10, 12., 1., True), (32, 42, 11., 1.1, True)]
    assert audit.cues(series)[0] == dict(motion=42, outline=None)
    series.append((64, 74, 9., 1.5, False))
    assert audit.cues(series)[0] == dict(motion=42, outline=None)
    series.append((96, 101, 7., 1.5, True))
    assert audit.cues(series)[0] == dict(motion=42, outline=101)


def test_lift_first_crossing_is_separate_from_confirmation():
    samples = [(0., 0.), (33., 1.1), (66., .99), (100., 1.01), (133., 2.1)]
    assert audit.sustained(samples, 1.) == dict(start=100., confirmed=133.)
    assert audit.sustained(samples, 2.) is None
    assert math.isclose(audit.lift_at(samples, 83.), 1.)
    assert audit.lift_at(samples, -5) is None
    assert audit.lift_at(samples, 134) is None
