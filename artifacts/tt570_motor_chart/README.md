# TT570 — Can a motor-side optical offset reuse a successful whole-arm movement?

**Not demonstrated.** A bounded local chart had some apparent signed control authority. On whole-release-held TT559 lessons the fitted chart predicted the actually issued correction slightly worse than making no change. The archived ordinary motor state was also recoverable on only part of the lesson corpus. No new native play or fresh set was opened.

## Intervention and what is already known

TT413 transformed camera and body inputs based on calibrated yaw, lost three formerly answered openings, and did not learn a local shift from actual same-ball successful changes. TT543 separately tested the current motor command from a genuinely measured extra camera frame with unchanged stored motor history. These establish that changing the observation presented to a direct reader can move the arm and interfere with good strokes. They do not tell us whether prior paid movements specify a useful input adaptation. TT538 and TT542 changed actual optical sampling/estimation, and TT567 and TT522 changed the actuator command itself. TT570 instead asks if a small displacement of the *current motor query* can recruit the original motor's learned multi-joint pattern.

The nominal TT553 remains unchanged, as do stereo, actual encoders and issued command reference, timing, and original TT478 far-opponent recordings. Only the current motor observation's three position coordinates change, within an ellipsoid with semiaxes 50 mm transverse, 55 mm depth, and 50 mm vertical. The six-component optical packet retains its original velocity and the same original phase-eligibility intervals. The ordinary motor state remains nominal and only the immediate readout from a temporary optical input changes. Zero calls the original motor on the original public input. The chart uses no new action basis, replayed control strip, hidden state, desired landing, or teacher at evaluation.

## What the archive identifies

All 24 profiled later TT559 receives were enrolled in the audit. Eleven were previously missed but later earned real answered returns under physically issued half help. Twelve had already paid under TT553 and constrain the target to zero, including cases for which a changed stroke would alter what reply comes next. One was an unhelped miss, not a zero-control training target. The same-body target is the *actual issued correction minus the archived TT553 command at that very same optical input, measured encoder state, and servo reference*. There is no subtraction of mismatched physical arm trajectories. The older TT553 lessons are baked into the frozen motor and their releases are not treated as held answers to a new adaptation.

The archive begins at the recorded public phase, not at the beginning of the full motor history. The audit admits only consecutive clocks with exact numerical reproduction of the nominal signed command. It recovered 121 of 217 material helped clocks, and enough contiguous frames for seven previously repaired releases and nine paid anchors, 273 total analyzed clocks. Four repairs did not reproduce the baseline within the permitted histories. The missing histories are especially relevant at −.49 to −.57 m, where the motor uses prior temporal observations and a cue can persist beyond its first selection. The record cannot separate missing temporal input from a different inferred prior action on all failed reconstructions. The measured retained subset therefore does not establish authority across the whole lesson population.

| Signed normalized control difference | RMS on reconstructed helped releases | RMS change on reconstructed paid anchors |
|---|---:|---:|
| No change | 0.3066 | 0 |
| Rank-three output control, fitted and whole-release-held | 0.3071 | 0.0275 |
| Input chart, fitted and whole-release-held | 0.3082 | 0.0419 |
| Diagnostic bounded linear chart projection, target given | 0.2216 | 0 |
| Actual frozen nonlinear readout at that diagnostic offset, target given | 0.2836 | 0 |

The per-clock linear projection removed a median 47.1% of within-release squared residual energy. This is a local projection diagnostic, not an upper bound on the nonlinear policy or an action the actor could select with its live information. Feeding those same target-informed offsets through the actual frozen nonlinear motor recovers much less. The fitted chart then shows no positive signed transfer on held releases over either zero or the equally parameterized rank-three additive output control. Both fitted controls met the preassigned paid-anchor action cap, which is evidence about issued command differences on these anchors, not evidence of preserving a real legal return. No repaired held release cleared the per-release five-percent signed RMS gain threshold.

The real TT559 half-help lessons remain useful. This test found neither a strong full-input chart nor a reliable way of selecting and transferring a displacement from present public input. With the registered gate negative, an older-donor warm-start comparison with TT558/553 would not address the measured limitation and was not opened. A more useful acquisition comparison would record the complete public decision state at the time of a physically issued lesson, then test whether a richer direct mechanism can express its measured effect without assuming a small change in ball position recruits it.

## Reproduce

The checked-in protocol pins the baseline, earlier evidence and physical outcomes. The archive audit took 1.6 process CPU seconds and did not initialize an arena. It saves per-release counts, exclusions, signed outcomes and actual nonlinear predictions in `archive-results.json`.

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 python -m scripts.experimental.tt570_motor_chart archive
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/test_tt570_motor_chart.py
```
