# CL1866 · Can the earlier track predict the wrist mark?

Locked before fitting or evaluating the predictor. The five CL1863
misses are known development examples. At first visible side clearance
their wrist centers moved 1.45–1.59 held radii horizontally, beyond the
1.25 identity limit. All five wrist exposures were later than the side
exposure. Predict the wrist center without reading that final position.
This is a passive discrepancy measurement. Never change any guard,
construct an activation, send a command or score a counterfactual hit.

## Prediction

Take the first saved side gate with allowed clearance and evidence.
Use only public marks and clocks through that read. Reconstruct the
most recent stationary lock strictly earlier using CL816. Retain the
first side clearance even if wrist continuity failed. Do not consult
the success or continuity flags in making a prediction. Disallow unseen
or stale views, repeated target wrist exposures and missing references.
Missing evidence gives no comparison. Keep all omissions in counts.

Express displacements in each held radius from that last locked center.
Given observed side fall d, project to wrist exposure time using
constant acceleration from rest, 490.5 radii per second squared. Denote
this distance D. Project wrist horizontal motion as D times the slope
of the earlier wrist ray through its held origin. Fit the slope by least
squares on earlier distinct descending positions, shrinking toward zero
with half a radius of support. Call this the local estimate. Also
compare a vertical projection with no earlier slope.

Learn an additive correction in projected radii per unit D from paired
camera measurements at first clearance on the **48 CL1813 landing**
offers. Only previously verified drops can teach. Targets are their
observed wrist offsets, never simulation positions or outcomes. Regress
on a constant, centered held wrist position and scale, side scale,
local slope, the discrepancy of the preceding wrist descent relative to
the side clock, and exposure offset. Use ridge penalty one with fixed
feature scales, no tuning or backpropagation. Keep the fitted prior
fixed throughout transfer. Compare one cyclic permutation of correction
labels, the first six and first 24 offers, the local prediction and
vertical projection. Also report estimates without correcting exposure
offset. No order or scene identity available in the predictor.

## Transfer and challenge

Test 24 CL1820 varied reset releases and 24 CL1863 landing releases
independently. Include all four CL1813 holds and four CL1863 holds.
Report coverage of all and the known five, mean and median Euclidean
prediction error in held wrist radii, and number within half a radius.
Compare to identity records and time remaining to first contact only
as evaluator diagnostics, including those with at least one full 30 Hz
interval. No timing information from contact goes into the estimate.

On each predictable transfer release vary the terminal wrist mark by
one radius in each cardinal direction. Repeat on the terminal side only
and both together, keeping the observation slice fixed. Swap the wrist
offset for the next predictable release's offset in the same panel,
reporting separations of at least half a radius separately. Challenge
the projection with ±8 ms relative calibration errors, with the final
mark hidden and with the preceding wrist exposure removed. These are
measurement perturbations after acquisition, not re-rendered trajectories.

Also read all eight CL1423 slower-camera scenes, with four positive
conditions including occlusion, ten negatives including hidden support
and 10–70 mm substitutions, plus a duplicate per scene checked then
excluded. Respect the delivered paired marks on the original film.
Report silence, timing and errors conditional on opportunity. No learning
from these challenges. A favorable optical discrepancy in a deliberately
false scene counts against identity even if an existing veto caught it.

Prior learning requires lower mean error than local and scrambled on
**each** independent release panel without fewer half-radius matches.
Flag evidence of identity only with all five misses inside half a radius,
at least 90% of predictable genuine simulated releases inside it on each transfer
panel, ≥90% detection of each class of one-radius shifts among clean
matches, and no within-tolerance negatives in CL1423. The stress set
is deliberately adversarial. Never infer operational permission from
this diagnostic. Report even if every hypothesis fails.
