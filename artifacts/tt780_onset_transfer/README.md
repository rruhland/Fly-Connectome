# Earlier rescues and the first two commands

The independent Astra review found that the coach often commanded less movement than the player at onset. On the 13 successful [TT778](../tt778_short_teacher/README.md) rescues a scalar fitted only on earlier examples reduced squared error in the first two reference increments by about a quarter. Measure actual legal awards in rehearsal and include successful controls.

Fit a multiplier from all five reference increments at the first two ticks. The running numerator accumulates the inner product of original and teaching increments, the denominator the squared original norm. Initialize both at 0.04 rad². At test time, when the norm of the first five joint tracking errors exceeds 0.15 rad, multiply the first two bounded joint commands by the current gain. The final gain was 0.512. The threshold came from inspecting these records.

On TT775, score every game before exposing any lesson from its failure. Then freeze the fit for TT754. Both use the ordinary movement only. TT775 excludes actual slow activations and TT754 excludes the TT768 slow group. Membership can depend on a later reading. These are conditional diagnostics, with recorded camera and simulated arm feedback. Neither the assignments nor future readings are policy inputs.

| Rule | TT775 / 97 | TT754 / 116 | Pooled gained / lost | Openings lost |
|---|---:|---:|---:|---:|
| Unchanged | 82 | 110 | 0 / 0 | 0 |
| Learned multiplier | 85 | 108 | 8 / 7 | 1 |
| Fixed half | 83 | 106 | 6 / 9 | 1 |
| Mean full correction | 78 | 99 | 8 / 23 | 2 |

The whole-movement alternative adds the mean teacher drive difference learned on previous rescues. [TT779](../tt779_rescue_phase/README.md) found promising repairs on failures alone. This comparison shows the cost on successes. No intervention cleared the transfer threshold. The original model agreed with 203 of 213 historical native labels. No live deployment.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt780_onset_transfer.py). Run `python -m scripts.experimental.tt780_onset_transfer run`. Preparation took 2.71 CPU seconds, grading 32.12.
