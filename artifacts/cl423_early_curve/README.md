# CL423 · Early visual curvature failed to improve the forecast

[Plan](PROTOCOL.md) · [Readout](../../scripts/continual/early_curve.py) · [Scoring](../../scripts/continual/early_curve_score.py) · [Predictions](results.json.gz) · [Tests](../../tests/test_early_curve.py)

[SpinDOE](https://github.com/cogsys-tuebingen/spindoe) uses a marked ball. Its [spin regressor](https://github.com/cogsys-tuebingen/spindoe/blob/main/python/spin_regressor.py) fits rotation through orientation observations with outlier rejection. Our public tracker supplies position and velocity. Test the residual change of velocity after accounting for drag and gravity. Fit a slope over up to ten consecutive intervals after removing the first two of the available segment. Short histories get a smaller feature. On 28 of 136 arrivals there were fewer than seven consecutive readings, so the feature was zero. Learn residual corrections to the initial CL420 forecast from later postbounce visual estimates in historical order. No spin label, reward or native state. Scrambling permutes practice features and draws unrelated features from practice for ongoing writes. Prediction always precedes the current write.

| Mean spatial discrepancy in mm | A | B | Total | A after four starts | B after four starts |
|---|---:|---:|---:|---:|---:|
| Original | 80.68 | 63.24 | 73.63 | 87.41 | 74.24 |
| Current cue only | 89.91 | 64.26 | 79.54 | 93.31 | 62.64 |
| Include curvature | 87.87 | 65.35 | 78.76 | 90.57 | 61.71 |
| Freeze after other panel | 84.71 | 70.65 | 79.02 | 86.65 | 67.52 |
| Start from empty | 98.61 | 63.06 | 84.23 | 107.73 | 71.80 |
| Scrambled | 89.04 | 64.24 | 79.02 | 92.98 | 63.88 |

**Stop.** Spatial discrepancy combines errors in horizontal position, height and time times 3.5 m/s. With curvature the separate absolute errors were 9.75 mm, 34.01 mm and 1.05 control ticks compared with 9.61 mm, 32.65 mm and .97 ticks originally. These numbers compare two visual predictions. No test of absolute spin accuracy.

**Exploratory finding.** Every forecast more than .09 seconds late occurred with only one to four consecutive inward observations. The six original CL420 attempts all lost. Launch 3217 leg 7 had 2 readings, an initial height prediction of .061 m and a later estimate of 1.034 m. The camera history contained missing packets followed by a large revision only one cycle after the cue. See [CL424](../cl424_packet_revision/README.md) for the intervention. Reproduce with module `scripts.continual.early_curve_score` in the CL161 environment, 1.09 CPU seconds.
