# CL1098 · Carrying the remaining tilt into the stroke helped one rigid setup

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/tilt_remainder.cjs) · [Simulation](../../scripts/continual/tilt_remainder.py) · [Checks](../../scripts/continual/tilt_remainder_score.py) · [Results](results.json) · [Tests](../../tests/test_tilt_remainder.py)

The preparation used up its 11 counts per pitch joint on every authorized [CL1096](../cl1096_drifting_desk/README.md) start. The player had learned different mount angles but issued the same preparation. Subtract the remaining signed angle, estimated grip plus issued offsets, from the pitch request before applying the usual ±4° aim limit. Compare with ignoring it and with a fixed 2.5° correction signed by the estimate on saturation. All three learn from earlier ball flights and encoder response. No additional preparation or change to movement limits.

| Over 32 releases | Original | Fixed magnitude | Learned remainder |
|---|---:|---:|---:|
| Active second contacts | 23 | 23 | 22 |
| Consecutive active pairs | 0 | 0 | 2 |
| All active hits | 23 | 23 | 24 |
| Edge exits after two contacts | 11 | 9 | 7 |
| Median absolute outgoing speed along paddle, mm/s | 158 | 65 | 79 |
| Median paddle speed, mm/s | 212 | 190 | 187 |

Speed medians cover all 26 authorized second contacts. **Both extra pairs occurred on the rigid setup** on releases 109630 and 109635. Two new active seconds on slow and fast came with three losses on mixed. All three scored two hits on the four first drops, missed six starts, shared three blade recovery flags and never acted on the four holds. On matched later windows measured rapid turns rose from 2.94 to 2.99/s and jerk from 693 to 727. No triples.

Reject for general use. The fixed correction reduced sideways speed even further without any pairs. Reducing drift alone did not solve the loss of upward speed on flexible mounts. Setup, rebound and flex covary, so these results cannot attribute the effect to flex alone.

Run `python -m scripts.continual.native_batch tilt_remainder 0 1 2 3`, then `python -m scripts.continual.tilt_remainder_score`. Generation 279.24 CPU seconds and checks 77.66.
