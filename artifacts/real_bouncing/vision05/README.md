# Vision 05 · The clock matters

Run `python -m scripts.bouncing.jitter_score`. See the [design](PROTOCOL.md)
and [matched scores](results.json). Each period has 40 independent streams,
equivalent to 20 trials with two independently randomized views. Scoring
is per view against known synthetic flight time. No fusion or real images.
Five percent of detections are removed at random. Both predictors see the
same pixels. Errors compare only common predictions. Estimates counts
include all frames that produced an estimated height, out of 24,000.

| Regime and clock | Height MAE (mm) | Next error (px) | Estimates | Matched / missed / spurious |
| --- | ---: | ---: | ---: | ---: |
| Regular capture, receipt | 4.88 | 9.23 | 16199 | 3676 / 364 / 59 |
| Regular capture, fitted | 1.99 | 5.56 | 16599 | 3729 / 311 / 15 |
| Variable capture, receipt | 1.42 | 4.83 | 16790 | 3754 / 295 / 4 |
| Variable capture, fitted | 4.44 | 8.19 | 16545 | 3760 / 289 / 64 |

The same host time sequence supports two different explanations. The fitted
clock wins only when the jitter occurs after capture. Camera read timestamps
alone cannot tell us which behavior describes the USB system. Retain raw
timestamps and test whether image prediction errors distinguish the cases.
