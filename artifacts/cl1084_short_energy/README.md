# CL1084 · Early movement helped the .53 ball but left a large speed deficit

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/short_energy.py) · [Results](results.json) · [Tests](../../tests/test_short_energy.py)

**The two shortest flights pose different problems.** At .45 every activated second impact required more speed than the CL761 steady demand cap of 306 mm/s. At .53 the median requirement was below that cap. With the running mean from [CL1083](../cl1083_ball_law/README.md), seven of eight contacts exceeded 50 mm/s and none rose 45 mm. The lower movement threshold alone would hide the energy shortfall.

| Assumed rebound | Second contacts / 8 | Original actual / required | Mean recall actual / required | Active seconds original / mean |
|---|---:|---:|---:|---:|
| .45 | 5 | −71 / 374 | −9 / 381 | 0 / 0 |
| .53 | 8 | 2 / 249 | 116 / 263 | 0 / 0 |
| .61 | 6 | 50 / 151 | 131 / 176 | 1 / 2 |
| .69 | 7 | 167 / 50 | 222 / 50 | 7 / 7 |

Speeds are medians in mm/s, taken separately for each player's actual contacts. Each of the four players reached contact two on all 26 activated offers. The other six offers were denied starts. Every .45 second contact in all four players required more than 306 mm/s. This cap is a scalar request for sustained motion. Actual face velocity can exceed it through transient effects or a different motion. Achievable velocity also depends on orientation, time left, command limits and previous movement.

## Evaluator only

Subtract the simulated gravity impulses from the first outgoing velocity to reconstruct the incoming vector at contact two. The change from this vector to the recorded outgoing vector identifies the normal. Check the normal restitution equation at every measured collision. Hold the time, incoming velocity, position and orientation fixed. A change in face speed changes vertical launch speed by that change times one plus restitution, projected onto the vertical using the normal. Solve for the least launch speed that can rise 45 mm in an uninterrupted free flight using the 600 Hz discrete gravity convention and any partial interval remaining at contact. Take the larger of the resulting threshold and 50 mm/s. The actual speed rule uses a strict inequality. Scoring is unchanged. This favorable estimate ignores later interference. Only event grading sees simulator truth. No new movement or hardware inference follows.

Run `python -m scripts.continual.short_energy`. Python CPU .64 s excluding Node and a serialization retry.
