# Range and timing calibration before the table bounce

The [wrist sensor](../../scripts/experimental/tt1123_wrist_phase.py) learned two coefficients from seven pairs of estimates made on the two earlier TT1051 practice paths. A small fixed pixel error creates a range error proportional to distance squared. The fit compensates the descending trajectory along the sight line. The odd control between exposures advances the preceding corrected reading, following the earlier stereo convention.

The [historical TT1052 live pilot](summary.json) earned 12 legal returns over six starts capped at two, after nine for the original wrist and eight for [TT1122](../tt1122_wrist_pilot/README.md). Every incoming tick had an estimate. Changes were developed after inspecting earlier results on these launches. [TT1124](../tt1124_wrist_transfer/README.md) tested the frozen change on different historical starts.

Use `WristPhase(nominal, memory)` where nominal is the earlier surveyed gripper chain with the TT1051 aperture and memory holds the learned TT1051 registration. Call `step(tick, image, q)` every 60 Hz control, supplying wrist RGB on even ticks and `None` on odd ticks. Construct a new sensor for each point. The optical and motor checkpoints are independent.

[Protocol](protocol.json) · [Fit](scale.json) · [Matched grades](matched.json) · [Live records](live.json.gz) · [Independent command replay](../tt1124_wrist_transfer/replay.json)
