# CL1051 · A delayed return increased residual blade movement

[Protocol](PROTOCOL.md) · [Command update](../../scripts/continual/shaped_return.cjs) · [Evaluator](../../scripts/continual/shaped_return.py) · [Results](results.json)

**Reject this return controller.** Use an input shaping experiment inspired by Singer and Seering's work on reducing residual vibration. Split each existing coordinated joint reference between its current and delayed values. Take the lag from half the learned oscillation period. Scale the delayed fraction by the estimated coupling and decay. Retain the original 30 ticks, two-count rate limits and target. Replay from the original drive and blade history of each CL1029 startup preparation including four held cases. These are independent simulation branches under the prior empty-space assumption. No ball or release authorization is evaluated.

| After the 30-tick preparation | Flexible mean path, mm | Flags / 26 | Rigid mean path, mm | Flags / 26 |
|---|---:|---:|---:|---:|
| Original | .560 | 4 | .045 | 0 |
| Local startup calibration | .745 | 7 | .045 | 0 |
| Rotated calibration | .560 | 4 | .105 | 1 |
| Average of four filters | .600 | 4 | .052 | 0 |

On flexible tools the final reference was reached 1.35 ticks later on average. The original 100 ms measurement window starts at the same time. On 102927 travel rose from 2.16 to 3.30 mm. Peak speed across all returns rose from 38.5 to 48.8 mm/s. The original motion flag checks 1 mm of travel or 50 mm/s peak speed. Measured turns fell from .96 to .93/s and rapid turns stayed .28/s. Median jerk per speed rose from 700 to 720 across 44 and 43 moving windows respectively. Still windows have no jerk ratio. No evidence here that the learned calibration improves readiness. Check the residual at a fixed time after the last movement separately from readiness at a fixed user deadline before interpreting why.

Run `python -m scripts.continual.shaped_return`. 24.61 Python CPU seconds excluding Node and a scoring retry for stationary returns.
