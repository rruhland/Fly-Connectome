# CL1486 · Learn the blade plane from ordinary strokes

[Protocol](PROTOCOL.md) · [Public estimator](../../scripts/continual/impact_frame.py) · [Results](results.json) · [Tests](../../tests/test_impact_frame.py)

**A transferred observation, with limited coverage.** After learning a reference from ordinary table play, the arm could estimate a roll change within .04 radians (2.29°) on 90 of 95 readable strokes with an altered tool. Counting all assigned attempts gives 90/112. In the unmodified conditions it exceeded the same tolerance on one of 47 readable attempts. No actions changed.

| Public history | Roll | Read / assigned | Within .04 | After swapping joint readings | Median error, rad | Faults read / active faults |
|---|---:|---:|---:|---:|---:|---:|
| CL370 | 0 | 20 / 24 | 19 | 6 | .0091 | 3 / 4 |
| CL370 | +.11 | 20 / 24 | 19 | 4 | .0065 | 9 / 11 |
| CL370 | −.11 | 21 / 24 | 18 | 7 | .0125 | 6 / 6 |
| CL371 | 0 | 27 / 32 | 27 | 4 | .0065 | 7 / 10 |
| CL371 | +.11 | 27 / 32 | 26 | 6 | .0073 | 14 / 17 |
| CL371 | −.11 | 27 / 32 | 27 | 6 | .0095 | 9 / 12 |

In each CL371 condition one assigned feed had no arm attempt. Conditions reuse launches. [CL370](../cl370_single_lesson/README.md) and [CL371](../cl371_lesson_repeat/README.md) had already tested corrections with other representations. We used the stored camera packets and joint readings from those runs, including misses, with no new trials or impact labels for the estimator. One regular example informed the observation window.

## What is learned

Use 216 readable encounters among 266 from CL488, CL523 and CL651. Find a last approaching and first receding velocity around the near end from 60 Hz processed packets. Remove the gravity contribution to the velocity difference. Estimate the intersection time of the two parabolic segments. Assume a pan axis, three parallel pitch axes and end roll, as in TT1065. Compare the eight axis sign combinations and five time alignments. Project each unit velocity jump into the plane normal to the handle in joint coordinates. Choose the convention maximizing the magnitude of the average squared complex projection. Squaring makes opposite strikes equivalent. Half its phase is the learned blade plane.

The fit chose signs (−1,−1,+1), a half-tick later encoder interpolation and a phase of −.8353 rad. Compare each new jump with this frame to estimate roll, capped at .24 rad. No marker fit, simulator pose or mounted examples were used in the fit. Public forecast quality, near-end axis convention and visible departures remain substantial assumptions. Arm morphology is supplied. The older actors generating the records used task assistance.

A median of up to three earlier valid readings reduced mean error vs last valid reading on all six histories. A fixed .105 rad with the last measured sign did better on three of four rotated histories. The fixed comparison has magnitude close to the imposed rotation. The two normal directions are indistinguishable from this fit. See [CL1487](../cl1487_shaft_impulse/README.md) for why that matters.

Run `python -m scripts.continual.impact_frame` from the repository root with the results file absent in a disposable checkout. CPU .76 s excluding imports.
