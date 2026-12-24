# CL945 · A longer correction reduced extra command variation

[Protocol](PROTOCOL.md) · [Movement and trials](../../scripts/continual/smooth_phase.py) · [Scoring](../../scripts/continual/smooth_phase_score.py) · [Results](results.json) · [Tests](../../tests/test_encoder_phase.py)

Reuse all 732 CL944 decisions from the switching streams. After the shared six controls, advance the remaining commands by the chosen number of cycles and distribute the omitted increments across the remaining approach. Taper the extra speed at both ends and keep the original rate limits. In the absence of clipping, integrated reference agrees with the shifted reference before impact. The controller uses the ordinary forecast clock. No online optimization or hidden arrival.

| Movement | Legal | Stable | Command variation | Peak jerk | Jerk/speed | Reversals |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 473 | 367 | 3.458 | 3438 | 419 | .433 |
| Eight-cycle cubic | 515 | 453 | 4.057 | 3563 | 437 | .783 |
| Distributed correction | 513 | 454 | 3.770 | 3565 | 429 | .768 |

Every control and prior shifted award matched. The new motion gained 45 and lost five versus unchanged, with all 159 original stock wins retained. The screen passed against the previous constants. [CL946](../cl946_phase_controls/README.md) gives those constants the same movement.

Measure command variation over all 46 controls including boundaries to zero. For realized movement, compare the five joint encoders up to the earliest contact, forecast clock or shared finite history. Eight comparisons ended before the requested window, discovered when the original check rejected missing samples. Reran all comparisons with a common cutoff and retained every trial. Compute 60 Hz differences, mean per-attempt peak jerk in rad/s³, jerk norm divided by speed norm and reversals across axes with adjacent speeds both above .06 rad/s. Reversals remain substantially higher than unchanged. This does not establish smoother whole games or less physical rebound.

Run `python -m scripts.continual.native_batch smooth_phase 0 1 2 3` then `python -m scripts.continual.smooth_phase_score`. Recorded CPU 146.42 s for the completed run.
