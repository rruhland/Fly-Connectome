# CL1669 · Can the ball and arm together tell us the camera delay?

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/gap_curvature.py) · [Replay](../../scripts/continual/gap_curvature_score.py) · [Records and hashes](results.json.gz) · [Tests](../../tests/test_gap_curvature.py)

**The estimated age was less accurate than a fixed 40 ms on all four simulated panels.** On the seven usable [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) flights, changing the assumed image scale moved the pooled estimate from 10 to 70 ms. Using only earlier evidence resolved zero additional first-lift classifications in [CL1664](../cl1664_grant_clock/README.md). Keep the camera-age uncertainty.

## What information is available?

[CL844](../cl844_ready_clock/README.md) and [CL1024](../cl1024_body_clock/README.md) compared measured arm motion with a separately observed paddle position during simulated startup. The public Desk log has a side-view ball-to-face gap and visibility flags. It omits the separate trajectory of the face. The stamp-to-control-read delay is observable, but exposure precedes the stamp. Estimating [which batch sees a frame](../cl857_host_delivery/README.md) does not determine when the camera exposed it.

For an independent measurement, take the interior of a visible rebound between two accepted lows, after subsequent confirmation. Use the [CL1664](../cl1664_grant_clock/PROTOCOL.md) filters. Require three or more interior marks whose stamps minus **every** candidate age lie inside the encoder trace. Use the same marks at all ages. Activation 52 lacked two retained lows. There were 3–8 interior marks on each other Desk attempt. Lessons are available to the following attempt only.

Assume a ballistic flight with constant acceleration and an image scale of 20 mm per held radius. At frame stamp t in seconds, add these three terms in mm.

- The optical gap multiplied by 20.
- Encoder-derived lift interpolated at t minus candidate camera age.
- The gravity correction 4905 × (t − mean stamp)².

An ideal path then differs from a straight line only by measurement error. Remove the best linear fit for each flight separately to eliminate starting height and velocity. For each candidate age in integer milliseconds from 10 to 70, accumulate squared residuals on earlier drops within this installation. Choose the minimum with ties favoring the default 40 ms. The estimator cannot use contact truth, release IDs, exposure times or later observations. Manual assumptions include the image scale, gravity and use of a rigid pose estimate.

For Desk use the public five-joint vertical lift derived from encoders. Simulation uses the [CL1239](../cl1239_opening_replay/README.md) local pitch derivative on measured counts in degrees. Only the evaluator reads each simulated exposure's start and end, averaging the stamp-to-midpoint ages over the same interior marks. No physical age measurement exists here.

## How ambiguous are the actual gaps?

Root mean square (RMS) residuals and thresholds in mm. The accepted set uses an illustrative 2 mm RMS error allowance for each flight. This is a sensitivity test. The camera noise has no measured bound in these files.

| Desk | Marks | Best age, ms | Best RMS | RMS at 40 ms | Compatible ages, ms | Synthetic tie, mm |
|---|---:|---:|---:|---:|---|---:|
| 51 | 5 | 30 | .70 | .76 | 10–70 | .764 |
| 53 | 6 | 28 | 1.54 | 1.70 | 10–58 | .413 |
| 54 | 8 | 70 | 3.52 | 4.07 | None | .566 |
| 55 | 3 | 70 | .81 | 1.70 | 10–70 | .530 |
| 56 | 4 | 49 | .13 | .38 | 10–70 | .008 |
| 57 | 4 | 65 | .68 | 1.13 | 10–70 | .653 |
| 58 | 6 | 59 | 1.77 | 1.98 | 10–15 and 39–70 | .060 |

Across the seven, the mean per-flight RMS error was 1.31 mm after fitting each age, 1.68 using 40 ms, and 1.97 ignoring the lift term. The pooled optimum was 61 ms, varying from 49 to 69 ms after leaving one flight out. Assuming 16 mm per radius moved the optimum to 10 ms, assuming 24 moved it to 70 ms. Reversing encoder motion gave 70 ms. At nominal scale no age fits all seven at 2 mm RMS. Even tolerating one failure leaves two separate ranges, 10–15 and 39–58 ms. For 54 the stationary-face residual (3.12 mm) beats every tested delay with a moving face.

## Two clocks can produce the same measurements

For each actual set of interior timestamps and measured lifts, create two artificial ballistic arcs, with ages 10 and 70 ms. Changing the age of a ballistic polynomial changes only its constant and linear terms. Those terms are unknown on every drop. Adjust the two launch heights and velocities so their **gap difference** is the difference between the two detrended lift traces. The smallest equal RMS allowance needed to observe their midpoint from either arc is half the RMS of that difference. The last column reports it. When the lift is moving at constant speed, the age is completely unobservable by this test.

The [construction](../../scripts/continual/gap_curvature_coverage.py) checks each artificial ball's acceleration and recovers both planted ages uniquely in the absence of measurement error. All seven synthetic pairs can be confused at less than .77 mm RMS per side. This result concerns the possible interior samples on those time grids. It does not say both ages fit every actual recorded gap, or that the constructed arcs share observed launch or impact conditions. The test grants the observer an ideal gravity model and omits perspective, exposure integration, lens distortion and blade flex. A constant mechanical delay between the encoders and the viewed face would add to camera age in the same interpolation term. [CL1302](../cl1302_lag_split/README.md) measured a large deflection bias on simulated active motion.

## Chronological comparison

Mean absolute error in ms for the next measured age. First offers start at 40 ms. Later includes later offers even when the first had no usable lesson. Local fits the current flight retrospectively. The two CL1546 clocks reuse the same launches. Each simulated panel has four histories. Ambiguous counts synthetic pairs at or below 2 mm RMS per side.

| Panel | Usable / offered | Ambiguous | First n / error | Later n | Fixed | Earlier flights | 16 mm | 24 mm | Inverted | Local |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CL1546 even | 13/16 | 12 | 3 / 4.6 | 10 | 13.2 | 14.5 | 16.6 | 12.8 | 35.9 | 16.9 |
| CL1546 locked | 12/16 | 12 | 2 / 5.5 | 10 | 10.7 | 17.3 | 22.9 | 8.1 | 22.9 | 23.4 |
| CL1570 mixed | 18/24 | 14 | 2 / 8.4 | 16 | 11.0 | 20.4 | 26.9 | 10.5 | 29.6 | 21.5 |
| CL1652 switch | 21/24 | 17 | 4 / 8.6 | 17 | 10.5 | 25.0 | 27.5 | 15.3 | 31.7 | 21.6 |

Prior estimates improved 13 later cases and worsened 35, with five ties. The nominal local minimum fell on an endpoint in 54 of 64 flights. Five simulated offers never activated and eleven more lacked an accepted pair. None of the paired flights failed the three-mark requirement.

## Does the uncertainty matter on the next attempt?

[Supplementary protocol](COVERAGE.md) · [Chronological age sets and lift ranges](coverage.json)

After 53, ages 10–58 ms remained compatible. After 54, none survived. Allowing one earlier inconsistent flight kept 10–58 for 55–58. Apply only each earlier set to [CL1664's median lift at the predicted first low](../cl1664_grant_clock/lift.svg) with ±.5 radius uncertainty in the current gap. Neither approach gave an additional unambiguous 1 mm classification. Only 54 was predicted and confirmed above threshold even with the original full range. These are estimates of movement from previous lifts. No contact or real control gain is established.

**Decision.** Reject this calibration. To distinguish camera age from compliant blade motion, a useful new record would include a timestamped rigid reference attached upstream of the blade and its independent pixel trajectory during already required motion. A sensor exposure midpoint synchronized to the host clock would be more direct. No camera, hardware, release or expiry changes were made.

## Reproduction

Use the CL1664 checkout and preserve the public Git object at aa3cc1bef6b0. Commands below recompute the results and verify saved content except timing. In a copy without the two generated files add `--record` to both modules in order. Generation took 1.33 CPU seconds, replay 3.84 and five tests 1.34, excluding inspection.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.gap_curvature_score
taskset -c 3 .venv/bin/python -m scripts.continual.gap_curvature_coverage
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_gap_curvature.py
```
