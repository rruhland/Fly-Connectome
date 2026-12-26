# CL1595 · The shoulder kept moving in the new direction

[Protocol](PROTOCOL.md) · [Predictor](../../scripts/continual/brake_distance.py) · [Scoring](../../scripts/continual/brake_distance_score.py) · [Results and input hashes](results.json.gz) · [Tests](../../tests/test_brake_distance.py)

**The stopping-distance correction made the next reading harder to predict on all eight later Desk activations.** Keep [CL1406](../cl1406_servo_distribution/README.md). Both missed all three abrupt shoulder reversals when the three pitch commands were unchanged. On each, the shoulder moved +2 counts then +1. Looking two reads each way preserves all three direction changes. This retrospective check uses future evidence.

## Learning from deceleration

Measure approach speed using the previous encoder increment and elapsed time. Estimate deceleration per axis from all measured slowdowns and estimate a resting offset from successive quiet intervals. Compare the projected distance to stop with remaining travel to the preceding request plus offset. Use the excess, capped at one interval of travel, to predict an additive error in the CL1406 forecast. Update a ridge coefficient per axis and direction as each measured increment arrives. This uses the recorded commands and previous readings. No simulation, movement change or physical mechanism inference.

Use 41–50 for previous experience, score 51–58 in order and clear transient history between activations. The archived CL1406 estimates and event probabilities match to 1e−10. An independent dense fit to completed observations reproduced the corrections. Errors below are mean absolute errors of raw signed increments in degrees, pooled over axes. A hold requires unchanged requests on all three axes. The first five are per activation. Brier loss compares the probability of an opposite change of at least two counts with its occurrence, conditional on incoming motion of at least two counts. The probability threshold for calling a reversal is .5.

| Method | All 591 | Held 216 | First five | Activation 51 | Brier on 181 | Held Brier on 46 | True / false calls |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1406 | .06863 | .04768 | .06501 | .07778 | .02094 | .05972 | 2 / 0 |
| Stopping distance | .06912 | .04816 | .06484 | .07780 | .02176 | .06168 | 2 / 0 |
| Velocity alone as correction | .06894 | .04800 | .06507 | .07774 | .02104 | .06124 | 2 / 0 |
| Freeze both after 50 | .07834 | .05639 | .08481 | .07610 | .02108 | .05842 | 2 / 0 |
| Both new at 51 | .07651 | .05322 | .07361 | .10933 | .02656 | .05807 | 1 / 1 |
| Both new each activation | .10902 | .07119 | .13828 | .10933 | .04378 | .06735 | 0 / 1 |

All controls start from the same table prior. Freezing only the correction gave .06959°, restarting it at 51 gave .07009° and clearing it on each activation .07079°. With updating, shoulder error rose .06696° to .06786°, wrist .06099° to .06166° and elbow fell .07794° to .07784°. No prior true calls displaced by the new correction. Applying the two-count threshold directly to the median gave the same two correct and zero false. The error disadvantage on holds remained after omitting any single activation from grading. Advancing or delaying the request one read, dropping the offset, using nominal time or smoothing just the velocity over two reads gave no held calls. Reconstructing the integer counts in both predictor and target gave .06922° vs .06863° without the correction.

## Reversal size and persistence

Two counts are about .176°. Read indices here start at zero at the first active request, following [CL849](../cl849_shoulder_exposure/README.md). The four signed increments straddle the central read. The next request column describes the request **one read after** the central read. Only late 56 kept the same pitch requests through the entire window including the hold comparison at its start.

| Activation / read | At center | Four increments | Two-read sums | Next request | CL1406 risk | Corrected risk |
|---|---|---|---|---|---:|---:|
| 51 / 8 | Held, write | −7 −4 +2 +1 | −11 → +3 | Held | .116 | .116 |
| 52 / 8 | Held, no write | −5 −5 +2 +1 | −10 → +3 | Changed | .044 | .000 |
| 53 / 23 | Changed | +1 −2 +6 +2 | −1 → +8 | Changed | .853 | .853 |
| 56 / 7 | Changed | −1 −2 +3 +2 | −3 → +5 | Changed | .117 | .117 |
| 56 / 23 | Held, no write | −2 −2 +2 +1 | −4 → +3 | Held | .027 | .027 |
| 57 / 16 | Changed | −1 −3 +2 +6 | −4 → +8 | Changed | .877 | .877 |

At the three held events the fitted correction coefficients for downward count motion were −.165, −.140 and −.063. Earlier motion associated the projected excess with **continued travel** relative to the base estimate. The corrections subtracted .66, .70 and .12 counts. Ranking by signed proximity to the estimated resting target alone gave .567 average precision on holds vs .283 for CL1406, .188 corrected, .178 excess alone and .093 speed. Among just 12 held negative shoulder approaches the corresponding values were .722, .500, .383, .589 and .417. These rankings on three events cannot calibrate a decision.

At one, two and three count cutoffs the abrupt totals were 32/317, 6/181 and 0/116, and on holds 9/102, 3/46 and 0/24. Moving only the central read one count in the adverse direction removes each two-count label. Under ideal nearest-count rounding, however, the error in a position **difference** is at most one count, so measured two-count motion retains its sign. This bound excludes sensing errors and timing ambiguity. These previously inspected histories cover only three axes and lack an independent blade motion measurement. No settling or stop recommendation.

Run `python -m scripts.continual.brake_distance_score` from the repository root with the archived Git object present and the new output absent. Python CPU 1.87 s. Five tests passed.
