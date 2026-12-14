import numpy as np

from scripts.continual.event_visibility import (
    brighten,
    grade_events,
    log_luma,
    polarity_proposal,
    signed_proxy,
)


def test_signed_proxy_and_static_gain_correction():
    image = np.full((6, 7, 3), 100, dtype=np.uint8)
    baseline = log_luma(image, 1)
    assert not signed_proxy(baseline - baseline, .12).any()
    gained = log_luma(brighten(image, 1.15), 1) - baseline
    assert (signed_proxy(gained, .12) == 1).all()
    assert not signed_proxy(gained, .12, centered=True).any()
    assert (signed_proxy(-gained, .12) == -1).all()


def test_event_only_proposal_and_mask_grading():
    events = np.zeros((7, 9), dtype=np.int8)
    events[3, 3:6] = [-1, 1, -1]
    events[0, 0] = 1
    assert polarity_proposal(events, 3) == [4, 2]
    assert polarity_proposal(np.abs(events), 3) is None

    target = np.zeros_like(events, dtype=bool)
    target[3, 3:5] = True
    grade = grade_events(events, 3, target, np.array([[4, 3]]), 1)
    assert grade == dict(events=4, ball_events=2, proposal=[4, 2], hit=True)
    assert not grade_events(events, 3, target, np.array([[7, 6]]), 1)['hit']
