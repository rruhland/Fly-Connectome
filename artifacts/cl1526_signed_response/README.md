# CL1526 · Can a learned joint response predict a signed change in drive?

**Reject the coupled linear predictor for stroke design.** On twelve held development launches it missed 16 of 17 decreases in point speed and all four decreases in loft. Per-joint filters made smaller loft errors on ten launches. The available interventions support fitting all 80 columns, but even precisely opposite applied changes produced asymmetric motion.

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/signed_response.py) · [Archive audit](../../scripts/continual/signed_response_archive.py) · [Scoring](../../scripts/continual/signed_response_score.py) · [Results](results.json) · [Tests](../../tests/test_signed_response.py)

## What was held out

Both [CL632](../cl632_braking_credit/README.md) and [CL880](../cl880_racket_drive/README.md) reuse all 93 CL486 approaches. Fitting used 56 cues on games 0–11, with 20 velocity feedback interventions per cue. Testing used the 37 cues on games 12–23 with a different, smooth signed pulse. The launch IDs, seeds, reply seeds, physical launch fingerprints and first public forecasts were unique. All replies stayed with their launch. The pulse generator and camera revision used existing assisted experience. These are reused development records.

The reader verifies the common archive pins, rosters, command and encoder prefixes and all unchanged stock tapes. It checked 3,294 intervals against the original game's rolling actions and references through recovery or termination. The optical revision is known at read four. Every test forecast starts there, using the existing command tapes clipped to the actual reference limits. The three arms share a separate forecast of the unchanged stroke from its own per-joint command filter. No future encoder enters any forecast. Its absolute errors of .094 m/s, 3.63° and 21.3 mm could limit the geometric comparison.

The model learned each branch's change from center from eight intervals of applied increments and earlier encoder increments, predicting one read ahead. Each rollout used its own predicted differences. One practice window ended early and was shortened for all branches. There were 25,400 fit rows including initial shared intervals. Before ridge, rank was 80 with condition number 148, also 80 and 133 on 19,060 fast rows. Regressing each latest command on all other columns left 23–38% of its squared norm, 25–48% at speed. These correlated rows are not independent samples.

## Signed movement near forecast arrival

Stock mean absolute errors of the half-difference between positive and negative, at the two reads before rounded arrival. The metric uses the learned rotary pose and the same incoming prediction for all branches. Point speed includes normal rotation. Distance measures mismatch of the ball center from the intended face center plus 26 mm along the normal. All 37 cues contributed. Average over reads, then cues within a launch, then launches.

| Predictor | Speed (m/s) | Loft (°) | Distance (mm) | Balanced speed sign | Balanced loft sign |
|---|---:|---:|---:|---:|---:|
| Coupled with encoder history | .07367 | .609 | 3.53 | .536 | .474 |
| Per-joint commands | .07355 | .507 | 2.82 | .500 | .491 |
| Duplicate own channels with history | .07451 | .493 | 3.09 | .536 | .491 |
| Coupled commands alone | .07298 | .634 | 3.26 | .500 | .481 |
| Commands shuffled within cue | .11169 | .615 | 2.80 | .601 | .500 |
| Predict no change | .11503 | 1.111 | 4.51 | 0 | 0 |

A constant positive sign scores .5. Balance averages each launch's accuracy where that sign occurs, then the two signs. For speed the full model got 57/57 increases and 1/17 decreases, for loft 65/70 and 0/4. The four loft decreases came from only two launches. Restricting to changes above .02 m/s and .25° preserved the problem. The full model lost to the per-joint command filter on speed in seven launches, and to both per-joint controls on loft in ten. Neither metric reached the planned 10% reduction. Removing the best launch for each comparison still left loft worse by .113° and .128°.

Changing damping on identical tapes gave .07369 m/s and .609° for the coupled model. In two cues, both scoring reads followed a divergence between the stock and altered-damping encoder traces. Excluding them left all 12 launches, .07158 m/s and .563° against .07163 and .464° per-joint. Agreement across dampings cannot rule out contact. These comparisons measure estimated blade motion, without solver impact labels, outcomes, active play or online adaptation.

## Reversing a command

The mean absolute even component, the signed branches' midpoint minus center, was .120 m/s and 1.052°. Its errors were .103 m/s and 1.314°. The odd component was .115 m/s and 1.111°. Considering only the odd term would hide substantial motion.

An exploratory check after scoring compared the norms of even and odd **increments** across all five axes from the cue through the last scored read. The median cue ratio was .220 for applied references and .625 for encoders. On game 21 leg 0 and game 23 leg 2, the applied changes mirrored one another to within 2.3 × 10⁻¹⁶ rad at every interval, yet the even encoder component was 73% of the odd norm on each. Both matched across dampings. This rules out command clipping alone in those examples. A purely linear map from differences must miss this component, even before turning joint motion into point speed. A state-dependent response to position error and prior velocity is worth a separate test.

## Reproduce

From the repository root, run with NumPy and pytest in the project environment. The full scoring run used 4.66 process CPU seconds on core 3. Nine tests passed. No simulator, player or safety changes.

```sh
export PYTHONPATH=.:src PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.signed_response_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_signed_response.py
```
