# CL1192 · Separate what the table taught from how certain it was

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/body_evidence.py) · [Verification](../../scripts/continual/body_evidence_score.py) · [Results](results.json) · [Tests](../../tests/test_hand_prompt.py)

Cross the mean and covariance of the CL952 joint fit with a generic delay kernel and covariance 4I. Train all four online on the same readings. A fifth predictor combines their estimates by the accumulated conditional likelihood of the observed increments at one encoder count noise. Compare equal weights and reversed evidence. Verify posterior odds and coefficients by a separate dense solve. As in [CL1191](../cl1191_cross_axis/README.md), each prediction uses the next three commands for a retrospective comparison, with parameters fixed before the next read. All updating models start before the first preparation.

| Nominal lift MAE, mm | Table | Table mean only | Table covariance only | Generic | Evidence | Uniform |
|---|---:|---:|---:|---:|---:|---:|
| Desk 65 with earlier practice | 1.614 | 1.585 | 1.623 | 1.585 | 1.585 | 1.593 |
| Starting at 51 | 1.830 | 1.752 | 1.887 | 1.785 | 1.775 | 1.761 |
| First activation alone at 51 | 2.263 | 2.362 | 2.392 | 2.586 | 2.518 | 2.361 |
| CL1186 measured, 29 second contacts | 2.464 | 1.723 | 2.360 | 1.696 | 2.188 | 2.060 |
| CL1188 lower, 30 second contacts | 2.173 | 1.693 | 1.885 | 1.633 | 2.046 | 1.804 |
| CL1190 cue, 28 second contacts | 2.244 | 1.799 | 2.165 | 1.787 | 2.118 | 1.899 |

The first activation here includes 26 overlapping prediction windows. All 176 recorded windows come from the same eight activations. The evidence learner gave about 81% weight to the transferred mean alone near simulated second contacts, yet did worse than uniform weighting on those windows. Generic alone led at all three simulated contact sets but cost 14% on first use in the recordings. Only the transferred mean with fresh uncertainty improved near every simulated contact set and stayed within 5% of the original recorded errors across both prior practice levels. Its 4.4% first-use loss remains material. Test that one in [CL1193](../cl1193_transfer_mean/README.md). No controller benefit follows directly.

Run `python -m scripts.continual.body_evidence_score` with the published Desk 65 Git object. Python CPU 4.11 s. Recomputed after CL1190 replay verification. Ignore screening on discarded pilot files.
