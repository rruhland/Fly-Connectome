# Keep the rays and expire the forecast

[TT1440](../../scripts/experimental/tt1440_retained_rays.py) keeps TT1416's optical history through a short occlusion. After 145 ms without a successful fit it again supplies the original wrist fallback, which can be empty. The internal crossing can still connect new observations with earlier rays for up to 240 ms. The two time limits separate the value of keeping measurements from the risk of steering with an old prediction.

**One stale estimate decided the result on historical start 6910.** The first command changed at tick 81 when TT1416 began supplying extra extrapolations. Testing each subset of three extrapolations isolated the effect at tick 83. Withholding that reading alone changed a failed return into two paid returns at the cutoff.

## Causal check on 6910

[TT1443](../tt1443_stale_intervention/protocol.json) repeated this single start eight times, keeping the TT1416 tracker active. It changed only whether the motor received the estimates at ticks 81, 82 and 83. Each run recomputed all subsequent movements, images and outcomes. The unmodified control matched the earlier game in every command, RGB hash, placement digest and event. All raw optical readings at the three ticks and the corresponding native ball states matched across runs. The native states were used only for grading.

| Readings withheld on ticks 81 and 82 | Send tick 83 | Withhold tick 83 |
|---|---:|---:|
| Neither | 0 | 2+ |
| 81 only | 0 | 2+ |
| 82 only | 0 | 2+ |
| Both | 0 | 2+ |

Each pair had identical motor inputs and actions up to tick 82 inclusive. The first command difference was at 83. The last successful fit was at tick 72. The three forecasts were 150, 167 and 183 ms old with respective position errors of 82.7, 88.1 and 93.4 mm. The experiment isolates the effect of supplying the last forecast on these deterministic simulation branches. The ticks were chosen retrospectively. They do not establish a generally optimal timeout or the independent effect of any one velocity or position component.

## Four matched games

[TT1441](protocol.json) used the same TT1054 assignments as TT1374 and TT1418, with the practiced pose, corrected 134° wrist, TT1110 calibration, 30 Hz wrist RGB and 60 Hz encoders and joint commands. Each game started at the TT937 checkpoint and retained public updates within the game. A plus indicates ongoing play at the two-return cutoff. Unmarked scores ended on an arm fault.

| Start | TT1371 short history | TT1416 extended output | TT1440 retained rays |
|---|---:|---:|---:|
| 4830 | 0 | 0 | 0 |
| 13355 | 2+ | 2+ | 2+ |
| 6910 | 2+ | 0 | 2+ |
| 13260 | 0 | 0 | 0 |

The revised player recovered the previous score. Its 6910 commands matched TT1371 exactly. On 13260 its commands matched TT1416 and both lost. Across 63 first-approach ticks where TT1371 and TT1440 both had estimates on identical ball flights, the 90th percentile position error fell from 90.35 to 65.89 mm. Velocity error at the same percentile fell from 2.292 to 0.339 m/s. Coverage was 63, 67 and 64 of 71 ticks respectively. No overall score gain over TT1371 was observed.

## Fixed-trajectory evidence

[TT1442](../../scripts/experimental/tt1442_retained_review.py) replayed the calibrated wrist packets, checking that TT1416 and TT1440 had identical fitted crossings, fit timestamps and history lengths across 2,768 control ticks. The table includes all incoming deliveries on each archived arm motion. Every error comparison uses the intersection of available ticks across the three algorithms. Repeated ticks within a game are correlated.

| Archived motion | Coverage TT1371 / TT1416 / TT1440 | Common ticks | 90th percentile position error in mm, same order |
|---|---:|---:|---:|
| TT1374 planes | 92 / 101 / 96 of 107 | 92 | 167.32 / 61.61 / 61.61 |
| TT1374 look | 94 / 98 / 95 of 102 | 94 | 36.96 / 26.42 / 36.96 |
| TT1345 | 68 / 68 / 68 of 103 | 68 | 30.49 / 30.49 / 30.49 |
| TT1349 | 106 / 114 / 106 of 118 | 106 | 26.27 / 26.27 / 26.27 |

On the TT1374 planes motion, retaining the history changed 20 readings relative to TT1371. Shortening the output horizon removed five additional predictions relative to TT1416 and kept all its gains on the common ticks. On the TT1374 look motion, shortening the horizon lost the improvement in the 90th percentile. The benefit depends on the trajectory. Real hardware and generalization remain untested.

[Optical evidence](../tt1442_retained_review/summary.json) · [Per-tick estimates](../tt1442_retained_review/incoming.json.gz) · [Live scores and interventions](summary.json) · [Event audit](../../scripts/experimental/tt1444_retention_audit.py)

Run the checks from the repository root.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1440_retained_rays.py
```
