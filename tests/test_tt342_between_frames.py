from dataclasses import replace

import numpy as np

from scripts.experimental.tt29_vision import Flight
from scripts.experimental.tt342_between_frames import synchronize


def test_observed_rebound_only_changes_elapsed_supported_crossing():
    model = dict(height=.77, restitution=.92, lateral_scale=.96,
                 low=[-.2, -1.3], high=[.2, -.5])
    fit = Flight(np.array([.01, -.77, .82]), np.array([.2, -3., -2.]),
                 1., .10, .004, .003, 4, False)
    for clock in (1., 1.01, 1.11):
        assert synchronize(fit, clock, model) is fit
    outside = replace(fit, position=np.array([.4, -.77, .82]))
    assert synchronize(outside, 1.04, model) is outside
    corrected = synchronize(fit, 1.04, model)
    assert corrected.time == 1.04 and corrected.bounced
    assert .77 < corrected.position[2] < .82 and corrected.velocity[2] > 0
    assert fit.advance(1.04)[0][2] < .77
    assert synchronize(corrected, 1.055, model) is corrected
