# CL2002 · Frozen first-offer comparison

Offline unsealed simulations only. Use the final mean after 112 updates for each motor. The population size is 20 plus one unperturbed mean on each of 48 common offers per update, or 112,896 practice reissues per motor. Use the seven learned centers for the forecast motor and one for its unconditional comparator. Estimate the same response from normal movement by training a separate ridge predictor on the first six completed active measurements and corresponding issued references of the unconditional motor, with and without the automatic calibration movement. That predictor never sees the ball labels. Keep the acquired steering and first-attempt prior from CL1992 in every test. Use CL1958 issues, receipts, holds and expiry at 30 Hz. No between-offer memory or further fitting.

The development pilot with seed 200205 showed 31 returns on the 21 fitted offers vs 26 unconditional with movement and 24 with CL1992. All had the same number of openings. All 30 pilot offers gave 48 vs 44 and 40. Keep both fits unchanged. The possible gain is worth measuring against stronger controls.

## Locked development panels

Write the actual [roster](roster.json.gz), laws, sensor noise and [input hashes](inputs.sha256) before playing. Use seed 200240 and 200 independent first offers from the ten CL1981 families in order, 20 per family. Camera seeds 20024000–20024199 with a changed rig every third block starting at block two. Use a rendered idle image and paired proxy sensor with the CL1965 research cue. The idle exposure is from the original stationary Ready before the pulse. The warmed camera pair takes the geometry at release as its initial stationary geometry. Do not treat any detection as authority to move.

Test all modes below with identical offers and clocks. Only the first six include physical calibration in the simulation.

| Mode | Direct rate weights |
|---|---|
| observe | Acquired response forecast with actual calibration receipts |
| wrong | Apply the forecast of another completed calibration, shifted circularly by three lanes |
| mean | Use the forecast motor at the training mean response |
| blind | Equal-exposure unconditional fit, calibration withheld |
| prior_move | CL1992 weights without body conditioning |
| during_move | Start blind and update from six completed active intervals |
| prior | CL1992 first-offer baseline |
| lag | Same baseline with only the positive shoulder and elbow response changed to post-decrease |
| fixed | Unconditional fit from stationary Ready |
| during | Start fixed and update from the same six-interval rule |
| transfer | Diagnostic only. Import observed calibration from the twin setup but leave the body in its unexcited state |

On the same first 60 settings separately change the idle image angle by alternating ±1.5°, raise independent calibration error from 0.1 to 0.36 count before rounding, or slow the actuator responses by .35–.65 of a read with bending frequencies ×.8 and flex gains ×1.35. Apply payload changes before both calibration and play. On the first ten use both full moving MJPG sensors with hand withdrawal and the CL1965 cross cue. Repeat observe, blind, prior and during. These overlapping challenges are diagnostics and the modeled perturbations are assumptions.

## Decision

Use all 140 fitted offers as primary. Report the 60 other offers and 40 weak fitted ones separately. Count first powered returns starting from impact two, successive pairs, triples, fours and eights, total powered contacts, waits and prior wins gained and displaced at the ordinary 45 and stricter 50 mm observed peaks. Seek higher fitted totals after dropping the best change versus both blind and prior, without loss of weak openings or overall fitted triples. Also compare against the actual same-drop alternative, wrong association and frozen response. Distinguish learning the right association from the effect of moving and the effect of motor practice. Report all-axis cost for issued and measured movement, matched-speed early intervals, calibration and half a second of continued motion during the hold. Keep the result conditional on the simulated laws regardless of outcomes.
