# CL1525 · The filtered correction predicts the wrong direction against the public readout

[Protocol](PROTOCOL.md) · [Response and directions](../../scripts/continual/filtered_drive.py) · [Audit](../../scripts/continual/filtered_drive_audit.py) · [Summary](../../scripts/continual/filtered_drive_score.py) · [Tests](../../tests/test_filtered_drive.py) · [Measurements](results.json)

**Do not advance the projection to active play.** At all five forecast offsets the filter predicted more signed speed for all 12 CL1516 nominal corrections. The public camera and encoder estimate decreased on all 12. At the retrieved instant median predicted change was +.061 m/s and median public change was −.074. These estimates use different clocks and point locations. Their disagreement alone cannot establish how the physical drive changed.

## Public reconstruction

Reconstruct the practiced [CL1507](../cl1507_response_transfer/README.md) blend, 46 rates and [CL1516](../cl1516_drive_margin/README.md) perturbation for all 12 opening cues. Original actions and references before recovery, selected correction metadata and first changed command reproduced. The latest tested time precedes recovery in each archived original. Start at the public encoder read with seven earlier reference increments, propagate the clipped targets through the eight-tap per-joint filter and transform predicted encoders using the learned rotary model. At five offsets from −1 through +1 read, interpolate joints and take the preceding one-read change of pose, including rotation at the forecast ball location. The commanded correction requested +.15 m/s. The model predicted median increases of .048, .058, .061, .060 and .057 m/s. Two corrections met all drive, angle and position tolerances throughout.

At center, median baseline blade-center error against the measured public trajectory was 40.4 mm. Replacing this baseline with the measured trajectory, then adding the same predicted joint change, still gave a positive speed contrast on all 12. Comparisons below use CL1516's public estimates at each arm's separately inferred encounter. Forward is its fixed response approximation.

| Mean absolute error in the paired change | Speed m/s | Loft ° | Forward m/s |
|---|---:|---:|---:|
| No change | .075 | .967 | .200 |
| Filtered | .132 | 1.126 | .295 |
| Filtered on observed baseline | .134 | 1.125 | .300 |

## Rank and usable motion

A different speed profile per joint cannot guarantee the desired angular velocity. Yet the original pulses enforce zero modeled displacement per axis at the forecast instant before position limits. There is only one locally adjustable output there. Add one raised-cosine position excursion per joint ending with no net reference change. Normalize each command column to .15 peak, speed to .05 m/s and angles to .5°. Estimate local sensitivities by centered differences of the entire bounded calculation. Protect the blade center in three dimensions at the forecast instant by removing directions that move it.

| Model directions | Rank two at center | Median smaller singular value at −1, −½, 0, +½, +1 reads |
|---|---:|---|
| Five original pulses | 0/12 | .287, .164, <.000001, .158, .281 |
| Plus five posture changes | 12/12 | .974, 1.052, 1.038, 1.008, .946 |

This is local rank in a model. To check finite change, use one regularized linear projection over the five offsets with weight .1 on squared coefficients and 3 mm center scale. Scale both signs equally to preserve .15 edit and .8 rate bounds. Check exact reference limits and nonlinear geometry. Demand at least half the requested signed effect and the protocol's tolerances at every offset.

| Request | Negative passes | Positive passes | Both signs |
|---|---:|---:|---:|
| ±.10 m/s, preserve loft | 11 | 8 | 8 |
| ±1°, preserve speed | 1 | 0 | 0 |

**Position limits explain part of the failure.** In an additional algebraic check, retain the bounded baseline but allow all incremental motion through the filter, including otherwise unavailable increments. Drive passes both signs on 12, loft on only one. The exact elbow target limit affected ten upward requests and flipped all ten downward at center. Median projected loft change was +.355° without the incremental loss and −1.247° with it. The original CL1516 pulse encountered differential shoulder limits on five cues even though none of the raw edits hit the rate cap. The other seven also disagreed with the public sign. Rank two alone does not warrant a motor change.

The file stores window columns in order of speed, loft, azimuth, three blade-center coordinates and approximate forward departure, in m/s, degrees and meters. The primary and additional controls were checked for exact reproduction. No new simulator runs, learned policy or qualification. Recreate in a disposable checkout without the generated JSON. Pilot, primary audit and two verification passes used 5.43 CPU seconds through process exit. Final internal measurement 1.59 CPU seconds. The combined CL1512, CL1516 and CL1525 tests passed.

```sh
python -m scripts.continual.filtered_drive_audit --pilot
python -m scripts.continual.filtered_drive_audit
python -m scripts.continual.filtered_drive_score
python -m pytest -q tests/test_filtered_drive.py
```
