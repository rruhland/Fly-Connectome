# CL1374 · One more frame improves most simulated forecasts

[Protocol](PROTOCOL.md) · [Saved-session reader](../../scripts/continual/flight_revision.py) · [Usage](../../docs/reconstruction/BOUNCE_CHECKS.md#forecast-the-next-rise) · [Training and evaluation](../../scripts/continual/flight_revision_score.py) · [Fit](revision.json) · [Results](results.json)

Keep the first-rise prediction. On the next usable side mark within 85 ms of the previous exposure, estimate the initial rebound speed from the changing gap and encoder lift, and include motion since the previous forecast. The revised ridge fit uses 84 earlier camera outcomes from the same CL1371 training set. The direct revision uses this fixed fit. The blend combines it with the previous local outcome estimator at the original motion similarity. Features use readings available at that time and earlier commands. Actual second impact and rise are used only for evaluation.

| Simulated panel | Offers | Second contacts | Early estimate with ≥2 cycles | Revision with ≥2 cycles | Frozen → revised MAE | Adaptive → blended MAE |
|---|---:|---:|---:|---:|---:|---:|
| Six [CL1372](../cl1372_motion_novelty/README.md) panels | 192 | 183 | 175 | 148 | 15.30 → 13.77 mm | 15.62 → 14.17 mm |
| Thirteen [CL1373](../cl1373_rise_transfer/README.md) panels | 416 | 389 | 325 | 318 | 26.87 → 19.01 mm | 27.59 → 21.00 mm |

Measure errors on the same revisions with at least 66.7 ms left before the second physical contact. Those counts assume 30 Hz and do not account for actuator lag. Direct revision improved 18 of 19 panels by mean error. On CL1343 error rose from 7.13 to 8.29 mm. CL1327 lost 13 of 27 opportunities at the two-cycle cutoff. In the two paired player comparisons from CL1373, direct revision ranked 6/13 correctly vs 5/13 frozen, and blended ranked 8/13 vs 9/13 adaptive. These comparisons require positive time only. Forecast accuracy is insufficient evidence for action choice.

**Recorded arm.** At 40 ms assumed delay the revision left two cycles before the fitted second low on five of eight Desk 65 activations. Direct revision still missed the later seven apparent rises by 40.93 mm on average vs 54.60 frozen. Blending with local experience gave 7.11 vs 7.08 mm at first rise. Keep the earlier estimate available. The scan uses an assumed local scale and sensor delay. No measured physical timings or heights, live motor, table result or improved play.

Run `python -m scripts.continual.flight_revision_score`. CPU 41.25 s. [Tests](../../tests/test_flight_revision.py) include truncating future inputs, altering the command at prediction time and withholding outcomes.
