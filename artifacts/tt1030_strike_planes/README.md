# TT1030 · Whole-arm target planes

A direct target-plane movement saved six practice faults and cost one win on the 53 unfamiliar TT969 approaches. The 96 alternatives together reached only **9 of 23 faults**, short of the 11 required to continue this design. The isolated reference reproduced 52 of the 53 original awards.

The [controller](../../scripts/experimental/tt1030_strike_planes.py) reads one ordinary optical drive six controls after onset. A forward model of joint motion and a calibrated map from encoder angle to paddle pose predict where the arm will be when the ball crosses a selected plane. A weighted linear inverse changes the whole movement toward the requested impact point, face direction and closing speed. It accounts for joint rate limits and smooths adjacent changes. Shared targets were evaluated on three planes with 32 optical target offsets each. Candidate comparison occurs only in the training teacher.

These are historical practice results with the entire set visible during selection. [TT1031](../tt1031_phase_programs/README.md) tried a different representation.

[Protocol](protocol.json) · [Results](summary.json)
