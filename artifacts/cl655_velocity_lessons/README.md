# CL655 · Departure differences were predictable but the corrections lost a win

[Protocol](PROTOCOL.md) · [Learning and control](../../scripts/continual/velocity_lessons.py) · [Checks](../../scripts/continual/velocity_lessons_score.py) · [Results](results.json) · [Tests](../../tests/test_effect_modes.py)

[CL642](../cl642_paired_vision/README.md) supplies 54 same-arrival pairs with two measured outgoing velocities across 29 launches. Predict the change in departing velocity from the change in achieved arm effects at the forecast. Exclude the scored launch from each fit. Mean vector error fell from .823 m/s for no change to .666 m/s. This uses achieved states measured retrospectively. It cannot tell a controller what to do in advance.

In the other direction fit the phase-aligned arm effect difference corresponding to a change in velocity. Collect 55 readable unmodified movements from CL651 static including seven failures. Look up nearby wins and use only the portion of a failure's velocity discrepancy beyond one local standard deviation along each axis. At a later cue pool those residuals with a zero prior, combine the paired differences and issue direct encoder feedback. The task_credit review suggested learning one-sided risks and separating unreadable outcomes. The arm never sees the evaluated shot's outcome until after control.

| CL510 decision rule | Legal / 93 | Stable at three heights | Saved / displaced vs unchanged |
|---|---:|---:|---:|
| Unchanged CL640 | 60 | 52 | 0 / 0 |
| Local correction | 59 | 51 | 0 / 1 |
| Reverse | 60 | 52 | 0 / 0 |
| Permuted paired label | 60 | 52 | 0 / 0 |
| Unconditional correction | 60 | 51 | 0 / 0 |
| Earlier rolling | 69 | 64 | 10 / 1 |

Stop direct paired correction. It changed 89 of 93 movements. The seven eligible errors provided little evidence of which other actions to change. Verified command reissue and both unchanged policies against CL640. Run `python -m scripts.continual.native_batch velocity_lessons 0 1 2 3`, then `python -m scripts.continual.velocity_lessons_score`. Primary implementation and verification, 76.34 CPU seconds.
