# CL311 · One optical experience transferred to new shots

[Protocol](PROTOCOL.md) · [Live player](../../scripts/continual/optical_servo.py) · [Matched controls](../../scripts/continual/optical_servo_controls.py) · [Reissue](../../scripts/continual/optical_servo_score.py) · [Results](results.json) · [Rendering profile](../../scripts/continual/optical_servo_profile.py)

The arm made **26/56 requested halves with memory vs 6/56 without**. The strongest constant reached 25, and retaining just the first optical observation reached 24. The first shot failed in all four sessions. An optical measurement during that failure improved performance on different later shots. Repeated updates did not reliably improve on that single observation. There were 28 distinct development launches, each played twice under different table damping. The two settings share inputs. No full streaks.

| Earlier information | Damping 65 target / legal | Damping 53 target / legal | Pooled targets |
|---|---:|---:|---:|
| All updates | 12 / 13 | 14 / 14 | 26 |
| Cleared or frozen | 1 / 1 | 5 / 6 | 6 |
| Constant half change | 3 / 3 | 8 / 9 | 11 |
| Constant full change | 7 / 7 | 18 / 18 | 25 |
| Constant extra drive alone | 3 / 3 | 7 / 7 | 10 |
| First measurement only | 10 / 11 | 14 / 14 | 24 |
| Latest measurement only | 9 / 10 | 8 / 9 | 17 |
| Forecast without extra drive | 5 / 5 | 10 / 11 | 15 |
| Measurements from legal shots | 11 / 12 | 12 / 13 | 23 |
| Measurements from faults | 10 / 11 | 17 / 17 | 27 |

Against reset the primary saved 11 and 9 targets with no displaced wins. On damping 65 it won six and lost one against the strongest pooled constant. On 53 it lost four and saved none. All four group margins over reset were positive. The improvement over fixed by one passed the stated threshold but lacks a consistent direction. Against first-only the primary saved four and lost two on 65 and exchanged two wins on 53. Continued updates failed the advancement criterion. All-updates hit 0/4 targets on first exposures, 2/4 on second exposures, 5/12 on shots three through five and 19/36 later. Of the 27 live legal returns, 16 stayed legal under both ±1 mm perturbations.

## What controlled the arm

A familiar opening was reissued to obtain an earned public cue. The experiment changed table damping at that cue. Each sign alternated within an independent 15 or 13 launch stream. The controller recalculates a bounded five-axis rate from the current reference each tick and stores an optical measurement from two rendered external cameras as soon as it becomes readable. The earliest contact margin was 2.25 ticks to rounding. All 56 contributed, including 29 later faults. The optical evidence predicts incoming flight errors. Reward is used for analysis and the filtered controls. No resulting event is consumed in advance. The CL241 practice lookup, initial camera forecast, fixed actuator lag and CL261 extra drive direction remain supplied. The sign is a requested goal. The estimate of how much to compensate changes with experience. Within a shot the requested contact remains fixed. No tested advantage from responding to deviations mid-motion.

Alternative commands and native outcomes use earlier observations from the live primary only. First-only sees the same initial action and observation. Filtered controls use the primary's past outcome signs. Each factual command was rebuilt and all live contacts and awards reproduced. Landing sides come from the native evaluator. A new closed-loop comparison under independent starts is needed.

## Timing

Under four concurrent workers, 3,380 feedback calls took 0.043 ms median and 0.346 ms p99. Preparing 56 initial goals took 2.10 ms median and 6.90 ms maximum. Neither stage exceeded 16.67 ms alone. Including simulated cameras, 947/3,380 missed that limit, p99 58.68 ms. [Separate profile](profile.json) replayed the first four arrivals of group B on damping 65 with exact non-timing observations, actions and events. The first comparison used Python container equality, replaced with NumPy equality across serialized sequences. In this isolated run 51/244 ticks exceeded 16.67 ms. The 122 stereo rendering calls took 12.96 ms median, 32.19 ms p99. Subtracting simulation image generation and readback left 1.23 ms median and 7.27 ms maximum with zero over budget. This excludes exposure, transport and motor communication on real hardware. No real-time hardware result.

Cost including startup and native controls was 404.23 worker CPU seconds plus 14.07 for the completed profile, excluding the aborted comparison. In the CL161 environment in a scratch checkout run `python -m scripts.continual.optical_servo SLOT` for slots 0–3, then `optical_servo_controls` for each. Audit with `python -m scripts.continual.optical_servo_score`. Reprofile with `python -m scripts.continual.optical_servo_profile`.
