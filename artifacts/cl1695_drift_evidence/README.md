# CL1695 · Which way will the ball move over the paddle?

**The first visible rise predicted the direction of every large optical drift in three simulated panels, 45/45. A pitch correction chosen by sign gained no hits even in hindsight.** All eight real Desk drifts went right, so a constant guess also got eight right. The learned correction to drift magnitude helped in simulation and failed on Desk. Keep the direction check for offline analysis only.

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/drift_evidence.py) · [Evaluation](../../scripts/continual/drift_evidence_score.py) · [Forecasts and grades](results.json) · [Tests](../../tests/test_drift_evidence.py)

## What the real arm could see

Read the eight [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations chronologically. The observation is the ball's horizontal offset x from the moving face in held ball radii. Vertical gap g uses the same scale. As in [CL1685](../cl1685_desk_rise/README.md), require a reconstructed point, recorded retention, face and size check, then a confirmed local low and first rise. Check again at the next retained mark. Batch retention alone cannot reconstruct controller state. Score against the change in x between the first two apparent lows on all readable marks. On 57 the retained first low came 32 ms later. On 52 there was no confirmed retained second low to learn from.

Project the change in x from the low to the current mark over 250 ms at constant speed. In the adjusted version subtract the apparent horizontal movement attributable to the change in gap, using the slope Δx/Δg from activation to the low as in [CL1131](../cl1131_fall_axis/README.md). This cancels any constant offset plus fixed multiple of g in x. It can also remove real lateral motion during descent. A stable sign survives independent ±.10 radius errors in each of the three x measurements at fixed gap. Intervals below are the exact resulting ranges of the adjusted forecast. They omit clock, vertical, projection and other errors and do not bound the actual drift.

| Desk | Observed drift | First rise and range | ms left | Next mark and range | ms left |
|---|---:|---:|---:|---:|---:|
| 51 | 2.28 | 1.19 [−.38, 2.76] | 96 | 1.73 [.95, 2.51] | 63 |
| 52 | 3.58 | 1.51 [−.05, 3.07] | 182 | 2.14 [1.51, 2.76] | 116 |
| 53 | 3.15 | 1.67 [.11, 3.24] | 181 | 1.41 [.62, 2.19] | 149 |
| 54 | 2.82 | 3.29 [1.72, 4.86] | 213 | 3.09 [2.31, 3.87] | 180 |
| 55 | .89 | 1.41 [−.15, 2.97] | 33 | 1.42 [.63, 2.20] | .1 |
| 56 | .95 | .48 [−1.09, 2.04] | 88 | 1.26 [.47, 2.04] | 54 |
| 57 | 2.42 | 1.44 [−.13, 3.00] | 88 | 1.88 [1.10, 2.66] | 55 |
| 58 | 2.40 | 2.14 [1.10, 3.19] | 118 | 2.67 [2.04, 3.29] | 84 |

Milliseconds left use the second apparent low's stamp less an assumed 40 ms age and the decision read. The 100 ms benchmark measures opportunity only. At either fixed read three stable signs had this time. **Waiting only when the first sign was uncertain** kept 58 and added 52, four in all. At 70 ms age plus 16.64 ms margin only 53 and 54 remained. This [exploratory check](ORDER.md) used the [same tolerance](../../scripts/continual/drift_evidence_order.py) after seeing the above cases.

## Does the cue travel?

Only public detections supplied features on [CL1652 carry](../cl1652_gap_transfer/README.md), [CL1668 flex](../cl1668_gentle_return/README.md) and [CL1693 signed](../cl1693_response_trial/README.md). Use the first five consecutive held marks for scale and the same strict size interval as [CL1664](../cl1664_grant_clock/README.md). Each panel has 24 drops, four independent histories, excluding holds. Respect missing activations and unconfirmed labels. Clear means absolute observed drift greater than one held radius. Right counts all positive targets. Last three columns give correct stable directions with 100 ms left assuming 40 ms age.

| Panel | Cues / scored | Right | First adjusted correct | Clear correct | First | Next | Wait if needed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk | 8 / 8 | 8 | 8 / 8 | 6 / 6 | 3 | 3 | 4 |
| Switch | 22 / 21 | 9 | 19 / 21 | 17 / 17 | 13 | 12 | 15 |
| Gentle | 23 / 23 | 8 | 21 / 23 | 13 / 13 | 3 | 16 | 16 |
| Signed | 23 / 23 | 11 | 21 / 23 | 15 / 15 | 7 | 13 | 13 |

The uncorrected first change already got all 45 clear simulated directions. Holding the face fixed and using only the ball's center change did too. The negative shift of the face by itself got 27/45. Even so, the ball center and relative motion disagreed on 11/67 scored simulated drops. Desk provides neither separate center here. A real leftward release, actual spin or true horizontal velocity cannot be identified from the one-sided result. [Conditional waiting](order.json) returned 46 stable simulated calls with no optical sign errors, abstained on 21 and had 44 early, falling to 34 with the added age margin.

## Can earlier drops teach how far?

Fit the residual of the adjusted forecast to the forecast and the projected change in gap divided by ten, using regularized least squares after each retained, confirmed return. Start each history with zero correction. Reverse subtracts that correction. Bias adds only the running mean residual. Mean predicts the prior mean observed drift. Later MAE uses held radii after excluding the first offer per history. First error is the same for adjusted and learning because the prior is empty.

| Panel | First n and MAE | Later n | Zero | Mean | Raw | Adjusted | Bias | Learn | Reverse | Next adjusted / learn |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Desk | 1 / 1.088 | 7 | 2.316 | .892 | .959 | .895 | .744 | .936 | 1.164 | .727 / .887 |
| Switch | 4 / .983 | 17 | 1.703 | 1.644 | .564 | .622 | .780 | .462 | .833 | .623 / .566 |
| Gentle | 3 / .882 | 20 | 1.150 | .544 | .692 | .452 | .408 | .354 | .610 | .475 / .318 |
| Signed | 4 / .172 | 19 | 1.347 | 1.082 | .786 | .605 | .512 | .533 | .697 | .602 / .475 |

Reject transfer of this correction. The 10% first-rise screen passed in each simulation, failed on Desk and lost the advantage over raw when removing setup 1 on Switch. On Desk 54 the learned estimate reached 4.85 against 2.82 observed. Omitting that score alone reversed the disadvantage against all four primary controls. Earlier forecasts stay fixed in this check.

## Does knowing the direction help action?

[Revision protocol](REVISION.md) · [Ceiling calculation](../../scripts/continual/drift_evidence_revision.py) · [Results](revision.json)

After all forecasts, use [CL1694](../cl1694_landing_access/README.md) as a separate grader. The adjusted first sign agreed with simulated world-y displacement between crossings one and two on 21/23, including all 11 lively drops eventually outside. Adding this forecast to x at the first low got the side of the later outside miss on 10/11, against 6/11 using x alone. On 169305 the true displacement was +1.05 mm but the later miss was −89.66 mm. Drift and eventual side answer different questions.

Both cue stages were available by public revision on 23/24. For the two lively opportunities to gain a hit under all three timings, the first and next marks preceded revision by 67 and 33 ms. Neither sign survived the .10 tolerance at either read. On 169332 the projected change went from +.022 to −.023 radii, with respective sign tolerances .0014 and .0029. On 169306 those tolerances were .012 and .033.

For each of 33 existing pitch interventions require preserving every nominal and every minimum score at −10, 0 and +10 ms shifts. Even choosing in hindsight, one intervention per sign of raw or adjusted drift at either stage left totals at 27 timing-minimum hits and 28 nominal. The same held allowing independent choices on every stable sign. Independent choices on all timely cases reached 29 and 30 by gaining those two hits. No further simulation, deployment, physical hit or retention claim. The finding concerns this library on recorded histories. Test preparations that retain useful continuations for both directions when the cue is uncertain.

## Reproduce

Use a separate copy with the three output JSON files absent and the original public Git object present. The [manifest](files.sha256) covers code, tests and local evidence. Input digests are in the JSON. Recorded CPU was .60 + .26 + .10 seconds including imports, excluding tests.

```sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src
.venv/bin/python -m scripts.continual.drift_evidence_score
.venv/bin/python -m scripts.continual.drift_evidence_revision
.venv/bin/python -m scripts.continual.drift_evidence_order
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_drift_evidence.py
```
