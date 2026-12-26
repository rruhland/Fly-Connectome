# CL1531 · Can a state-dependent response recover asymmetric motion?

Locked before fitting on the new split. [CL1526](../cl1526_signed_response/README.md) found two approaches with nearly exact mirrored changes in applied increments, but sizeable midpoint offsets of measured motion. A linear model of the change in encoder velocity cannot produce that even term for opposite changes. Test whether a learned response to the public reference gap and recent movement can.

## Reuse and separation

Reverse the CL1526 split. Fit on CL632 games 12–23 only. Test CL880 games 0–11, every leg, on the same two forecast reads as before. Use the same upstream matching, disjointness and clipping checks. The launches are reused and both halves contributed to earlier work. No CL880 signed effects from these 12 games were scored in CL1526. No previous model parameters carry over. All forecasts at read four, recursively predicting every later encoder from the fixed clipped tapes. Score stock once and check sensitivity before detectable medium divergence. No event or outcome inputs. No simulation or policy changes.

## Model

Use all CL632 branches including center through the common valid pre-arrival window. Fit next measured increment for each joint separately in stride units. Predict from the new applied reference minus current measured position (gap), latest measured increment (speed), previous speed, latest issued increment, current measured position and a constant. The nonlinear model adds hinges on speed and on gap minus a fixed multiple of speed (0, .5, 1, 2 and 3). Use symmetric knots at 0, ±.25, ±.5, ±1 and ±2 strides. This models different responses on each side of a braking or actuator limit without inferring a hidden controller. Use least squares with ridge .1 in stride units. Bound each prediction to the observed training range for that joint. Compare a linear state fit on the same examples, the refitted CL1526 per-axis and coupled models, and zero change. No tuning after seeing results.

## Decision

Use the same launch-weighted point speed, loft and center distance. Along with the odd half-difference of signed branches, make their even midpoint shift from center a primary test. Require at least 10% lower even speed and loft errors than the linear state fit, the CL1526 diagonal command filter and zero change, and still beat all three after leaving any one launch out. Require no increase in either odd speed or odd loft error vs the diagonal filter and balanced odd sign accuracy above .5 with both signs represented. Report signs and magnitudes for both components, center forecast error, missing windows and possible early contact. Retain only as a candidate response model if all pass. No deployment or online claim.
