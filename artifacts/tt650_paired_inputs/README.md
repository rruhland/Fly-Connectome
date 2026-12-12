# Can practice teach how to respond to a change in the ball path?

**Yes at the practiced posture in the training model.** Training on two different optical estimates and testing halfway back toward the original estimate gave 94 legal movements on 118 intermediate inputs, up from 85. At the original 59 observations, the mean of the two learned commands turned five model failures into successes and spoiled none. [TT651](../tt651_response_transfer/README.md) checks how much came from practice and whether it transfers.

An independent Astra review found that the TT645 local affine readout relied heavily on negative weights for many difficult shots. We call the sum of absolute weights above 2.65 high extrapolation. The threshold was chosen after looking at the first two cohorts. Raw counts below are failures. The TT645 columns use model grades apart from TT648, where both policies ran live.

| Cohort | TT645 high | TT645 low | TT553 high | TT553 low |
|---|---:|---:|---:|---:|
| TT568 | 17/59 | 6/89 | 16/59 | 8/89 |
| TT571 | 15/67 | 7/111 | 15/67 | 9/111 |
| TT648 | 3/8 | 3/16 | 3/8 | 5/16 |

The same pattern on TT553 suggests high extrapolation identifies difficult arrivals. It cannot establish that negative weights cause the failures.

For each of the 59 TT568 cases, take the difference between the public ball vector and its reconstruction from the local fit. Add and subtract this difference, limiting vertical displacement and approximate movement at 110 ms. These are synthetic sights for a training-only nominal body. Keep its 24 previous controls and observed encoders fixed. At each sight, try the current policy and 32 simultaneous five-joint changes across two phases. Select a low-cost legal response or, when all fail, the lowest-cost attempt. The original movement succeeded at 82 of 118 endpoints, the teacher found a legal movement at 95. Forty of 59 had an option at both endpoints.

| Movement at intermediate sights | Legal / 118 | Gains | Losses |
|---|---:|---:|---:|
| Recompute direct prior | 85 | 0 | 0 |
| Keep original movement | 84 | 3 | 4 |
| Average both learned movements | 88 | 9 | 6 |
| Interpolate in the observed direction | 94 | 10 | 1 |
| Reverse that direction | 90 | 11 | 6 |

Each posture contributes two intermediate probes. The 59 postures come from 20 parent games. No claim of independent trials or native improvement. Scoring and fitting took 70.5 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Training](../../scripts/experimental/tt650_paired_inputs.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt650_paired_inputs "$i" & done
wait
python -m scripts.experimental.tt650_report
```
