# Measure the paddle path even when the ball disappears

The incoming camera reading at cue +10 is held fixed. Predict the tangential offset using the TT691 arm and TT395 optical calibration. When the actual joint readings reach +20, repeat that measurement on the encoder path. Teach the difference by recursive ridge, using fourfold weight for a miss. Only the motor estimate changes. A separate diagnostic uses actual ball and paddle centers at contact, projected with the last pre-contact encoder face.

| Calibration | Mean error in mm | Error on faults | Native radius error | Edge faults in highest 2% |
|---|---:|---:|---:|---:|
| Unchanged | 4.56 | 4.96 | 4.25 | 20 |
| Reset | 4.83 | 5.63 | 4.52 | 19 |
| Successes | 3.97 | 4.78 | 3.98 | 21 |
| Mistakes | 5.20 | 5.64 | 4.47 | 20 |
| Locked | 4.00 | 4.75 | 4.02 | 21 |
| Carry | 3.98 | 4.75 | 3.97 | 21 |

After TT775, 1,758 of 1,853 ordinary movements provided encoder targets, including 38 of 43 faults. Carry improved mean error by 12.7%, below 15%. The uncorrected radius ≥70 mm already flagged 23 of 24 diagnostic edge cases with 22 paid shots and two other faults. Carry flagged 22 edge cases. **Keep the original measurement.** All games are historical. Playback took 11.24 CPU seconds.

[Protocol](protocol.json) · [Summary](summary.json) · [Predictions](rows.json.gz) · [Code](../../scripts/experimental/tt802_encoder_credit.py). Run `python -m scripts.experimental.tt802_encoder_credit run`.
