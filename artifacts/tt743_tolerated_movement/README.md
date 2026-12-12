# Learn from differences between physically tested movements

**Stop this credit rule.** The unmodified refreshed learner achieved 330/349 in TT670 rehearsal. During sequential training it achieved 323, and at the endpoint 324. A comparison trained only on the mean successful movement reached 330 at the endpoint.

| Practice method | All 349 | TT741 lessons / 44 | Other 305 | Gained / lost vs refreshed |
|---|---:|---:|---:|---:|
| Frozen refresh | 330 | 30 | 300 | 0 / 0 |
| Before each paired update | 323 | 28 | 295 | 6 / 13 |
| After the sequence | 324 | 30 | 294 | 8 / 14 |
| Positive-only endpoint | 330 | 33 | 297 | 10 / 10 |

At each TT741 practice receipt, first evaluate the current movement. Then supply its four scored training alternatives. Project the current 40 coefficients onto the line along which the four actions differ. When the closest tested movement failed, move along that line to the nearest successful one. Use zero correction for an existing win and skip cases without a success. Fit the corrections incrementally using a recursive Gaussian kernel regression at each of the eleven optical clocks, regularization 0.1. The prior is always the same TT742 readout.

Of 44 physical teaching cases, 38 had a paid option and 13 produced a nonzero correction at some clock. TT741 tested each complete movement with coefficients set at onset. A policy which keeps revising the coefficients can issue a different sequence. In these 44 cases TT742's cue-only rehearsal matched all 44 actual cue-only outcomes. The refreshed rehearsal differed from those physical outcomes on eight cases. Treating a label from the first forecast as evidence about individual later commands is unreliable. Directly evaluate the movement that will be issued in future practice.

The 305 other receipts have no paired teacher updates. They share starts with the labeled subset. This is a historical rehearsal test and cannot establish live learning or independent transfer. Prediction and updates took 3.1 CPU seconds. Worker grading took 66.9. The criterion for testing TT710 was missed.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt743_tolerated_movement.py)

```bash
python -m scripts.experimental.tt743_tolerated_movement run
```
