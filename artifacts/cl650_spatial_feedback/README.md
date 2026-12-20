# CL650 · A better crossing estimate was a worse movement instruction

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/spatial_feedback.py) · [Verification](../../scripts/continual/spatial_feedback_score.py) · [Results](results.json) · [Tests](../../tests/test_moving_forecast.py)

For longer approaches the approach_design reviewer identified a more accurate observation at the fifth valid inbound packet counting from a visible vertical reversal. Take a fresh spatial reading there, before the later reference crossing. Change the remaining desired positions at their old times while preserving speed features and all actual joint history. The online controller fits the fraction of the discrepancy to use separately for horizontal and vertical coordinates. Fit against later public estimates, irrespective of reward. The reset clears this fit alone. All variants keep CL649 twice on short histories and continue updating the body.

| Late spatial rule | Eight development starts | Total | Median | Zeros |
|---|---|---:|---:|---:|
| No change, CL649 twice | 12 2 8 8 3 4 2 1 | 40 | 3.5 | 0 |
| Full displacement | 3 2 1 2 0 2 1 2 | 13 | 2 | 1 |
| Online calibration | 4 3 1 2 0 2 4 2 | 18 | 2 | 1 |
| Reset calibration | 4 3 1 3 0 4 4 2 | 21 | 3 | 1 |
| Reverse | 2 1 2 6 0 5 3 5 | 24 | 2.5 | 1 |

On 17 full-displacement approaches with later observations, mean absolute horizontal and height discrepancies fell from 8.68 and 13.23 mm to 2.00 and 2.22 mm. Different controllers encountered different subsequent shots. Calibration beat full by five, lost three to reset and six to reverse. None beat leaving the original movement alone. An accurate forecast can still be a poor input to an effect library trained on biased early forecasts, particularly late in a movement. This mechanism remains a hypothesis. Stop this readout.

All 32 games passed public and independent native replay. Run `python -m scripts.continual.native_batch spatial_feedback 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.spatial_feedback_score`. Primary implementation and verification, 382.39 CPU seconds.
