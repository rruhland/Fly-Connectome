# CL1382 · Separate the arm's common response from the individual joints

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/group_response.py) · [Fit](fit.json) · [Comparison](../../scripts/continual/group_response_score.py) · [Results](results.json)

CL1368 conditions each joint increment on that joint's estimated response over three reads. Add ten coefficients, giving the mean early response a separate effect on the shared drive as a function of optical time. Initial gains are zero. Train the original and extended functions from identical CL1368 behavior with paired random draws. Search 38 generations of 80 candidates and 32 releases, select on 320 samples, all from the 64 prior practice starts. Same weak surface objective and motion penalty. Vary the three actuator transients together and independently, plus spin, shoulder travel and timing. Simulated feedback adds a noisy fraction of the true response shift to an earlier estimate. Selection second hits went from 179 to 185 (joint) and 187 (group), no pairs.

Fixed-history screen on [CL1381](../cl1381_motion_delay/README.md), 32 offers repeated at five shifts. Each entry counts consecutive powered hits after first contact. Matched uses the true change in early response. Reversed subtracts it. Pooled gives every joint the matched mean. These are assisted sensitivity tests.

| Inputs | CL1368 | Joint retrained | Group retrained |
|---|---|---|---|
| Matched | 83 | 89 | 90 |
| Original | 86 | 84 | 84 |
| Reversed | 79 | 75 | 82 |
| Pooled | 73 | 72 | 73 |
| Matched, .54 only | 15 | 19 | 21 |
| No shift, both levels | 19 | 20 | 20 |

Only two matched pairs each, on faster responses. Mean squared change in pitch increments over the first 20 active exchanges was 10.04, 9.39 and 9.95 counts² with matched input. Group improved over missing response updates and CL1368. The one-hit margin over joint alone is weak evidence for adding capacity. Try fresh camera histories with estimates learned at run time.

Run `python -m scripts.continual.group_response` then `python -m scripts.continual.group_response_score`. CPU 34.60 seconds excluding external processes.
