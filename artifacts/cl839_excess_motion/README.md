# CL839 · Predicting excess movement did not identify a better command

[Analysis and replay](../../scripts/continual/excess_motion.py) · [Measurements and scores](results.json) · [Checks](../../tests/test_excess_motion.py)

**Reject this action rule.** In all 24 paired first desk histories, including the current command improved the association between a table model's score and subsequent excess movement. When only that command changed in a second simulation panel, the predicted and actual changes correlated at −.110. The 89 changes predicted to help increased summed excess travel by 1.065°. This exploratory study was designed and run after inspecting the histories. It had no preregistration.

## Recorded motion

For each pitch joint, measure the path traveled over 100 ms minus the absolute change from start to end. Turning back adds twice the smaller of the opposing distances. A monotonic movement scores zero even if its speed changes abruptly. The signal covers only the shoulder, elbow and wrist. It cannot establish whole-arm smoothness.

Use [CL823](../cl823_motor_evidence/README.md)'s public encoder and command histories. At each read take the current issued reference change, the two preceding changes, the previous reference minus the current encoder angle, and the two most recent encoder increments. Normalize by the native maximum change per write, 3.973° at 60 Hz on table and 8 counts (0.703125°) at 30 Hz on desk. Fit all 21 unique products of these six quantities by least squares with identity ridge, pooling the three joints. Use the same units for the movement label. Exclude feature norms at or below 0.0001 and incomplete windows. Require all six table or three desk intervals to finish before using a label. Respect table point resets. The scores here use finished donor histories with no further fitting on the recipient.

| Mean within-history Pearson correlation | Full model | Refit omitting current change | Reverse current change at read | Squared command acceleration |
|---|---:|---:|---:|---:|
| Table to first desk | .457 | .332 | .182 | .242 |
| Desk pair to held table | .240 | .256 | .092 | .027 |
| Table to held table | .585 | .556 | .309 | .027 |

Pair 24 CL651 games in order with 24 CL807 first visits including preparation. Each desk pair includes the CL814 supervised return and second offer. Use eight CL710 held games three times each, with different donors. Full beat omission on 24/24 first desk histories, 6/24 desk-to-table pairings and 17/24 table-to-table pairings. The simple score squares the difference between consecutive issued increments. The saved results also include sums of squared second and third differences in native units, with an initial zero movement history. These retrospective observations can reflect subsequent policy responses and the state that elicited the action.

## Change one command

Pool all 24 table donors for the action test. Take the [CL834](../cl834_crossed_desk/README.md) visually adjusted, updating arm. Preserve preparation, fixed disturbance direction, assumed nominal grip, 18 first offers and six waits. Two missed drops and all waits produced no applicable reads. On each of the 563 remaining readouts use its current estimated joint response and forecast deadline. Reconstruct the [CL761](../../scripts/continual/common_lift.cjs) matrix of current pitch and four speed sensitivities. The four filters come from simulated tool training in CL758. Use the controller's Ready levers of −4.936, −5.403 and −4.154 mm/degree and its scales .35° and .032 m/s. The median largest and smallest singular values were 4.219 and .050.

Try both signs of the least sensitive right singular vector rescaled to a maximum of four counts. Round the new reference as the controller does. Require a change within eight counts per write and an absolute reference within 34 counts. Require modeled pitch change ≤.0875° and speed change ≤4 mm/s on each filter. These are calculated tolerances on a local model. Actual lift, strikes and landing were never verified. Of 563 reads, 362 had a baseline step at the rate limit, 266 admitted at least one alternative and 56 admitted a reduction in the norm of the command's second difference.

[CL835](../../scripts/continual/matched_rebound.cjs) replays every original command from preparation and verifies the assigned simulated measurements exactly. Reconstruct public encoders by rounding to 4096 counts/turn, checking agreement in absolute and Ready-relative coordinates. Only the current change in the six features differs across alternatives. Sum the three predicted differences. For evaluation only use the simulator's unrounded pitch angles over the following 100 ms. Include the assigned recurrent disturbance and a separate replay with no disturbance. No sign, offer identity, future action, ball state, strike label or unrounded angle enters the prediction.

Twenty late reads on seven offers lacked three subsequent intervals. The 258 eligible reads with alternatives and complete windows supplied 415 separate interventions. Attempt to keep subsequent references identical, clipping only to maintain the rate limit. The stricter subset keeps all three following receipts exactly, including the write at the final read. This selects 258 alternatives on 173 reads using later receipts solely for analysis.

| Interventions | Score vs measured change | Command acceleration vs measured change | Predicted reductions | Actually lower / higher | Sum of change on predicted reductions |
|---|---:|---:|---:|---:|---:|
| All 415, clipping allowed | .050 | .296 | 164 | 65 / 51 | −2.519° |
| 258 with unchanged later receipts | −.110 | .173 | 89 | 18 / 38 | +1.065° |

Here command acceleration is the change in Euclidean norm of the three command second differences. The 17 fixed-receipt alternatives reducing this simple score lowered total excess by .997° with five improvements and three regressions. The selections differ in size. Differences within 1e−8° count as ties. With no disturbance, the 89 predicted reductions still raised total excess by .464°. In the JSON, correlation rows are the learned score and acceleration comparator, columns are assigned and quiet motion.

Each intervention restarts at the original history. Multiple alternatives on overlapping windows are dependent. Sums describe separate interventions, never a single run. The test simulates commands alone without a new ball, camera or policy response. It demonstrates no behavioral transfer, active table retention, or physical result.

## Reproduce

Run from the repository root with Node, NumPy, the CL823 and CL834 inputs and the pinned public Desk 65 object used by CL835. One worker. This reproduction used 2.18 Python CPU seconds and 12.91 child CPU seconds, excluding earlier exploratory runs and tests. All four checks passed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.excess_motion
.venv/bin/python -m pytest -q tests/test_excess_motion.py
```
