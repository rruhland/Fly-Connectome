# CL1613 · A gentler transition when vision lapses

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/camera_brake.cjs) · [Active simulation](../../scripts/continual/camera_brake.py) · [Replay](../../scripts/continual/camera_brake_score.py) · [Scores](results.json) · [Tests](../../tests/test_camera_brake.py)

**The bound removed all 16 abrupt transitions and reduced the worst post-stop motion on both panels. A brief interruption cost one hit. Keep the original controller.** This is an active simulation of the previous CL1530 player with the new constraint. It uses the same disturbances and exposure schedules as the archived [mixed](../cl1570_settle_credit/README.md) and [inward](../cl1546_desk_span/README.md) comparisons.

Every 30 Hz decision uses accepted images available so far. When one missing exchange would exhaust the 120 ms time limit, cap each pitch increment at four counts (.352°). The learner receives its own adjusted command. Subsequent camera images, tracking, joint readings, impact and learning all respond to the changed action. There is no exemption from expiry. Rebuild decisions in Python, replay the command histories, verify image receipts and match each group until the first departure from the reference.

| Offers | Action | Active | Hits / singles or better / pairs / triples | Abrupt / observed stops | Post-stop travel ° p50 / p90 / max |
|---|---|---:|---:|---:|---:|
| 24 mixed | Base | 21 | 23 / 18 / 4 / 1 | 10 / 20 | .684 / 2.235 / 2.844 |
| | Cap | 21 | 22 / 17 / 4 / 1 | 0 / 20 | .682 / 1.975 / 2.341 |
| 16 inward | Base | 16 | 9 / 5 / 4 / 0 | 6 / 16 | .489 / 2.329 / 2.680 |
| | Cap | 16 | 9 / 5 / 4 / 0 | 0 / 16 | .475 / 2.183 / 2.355 |

Eight additional held controls stayed inactive. Both players scored 0, 1, 0, 1 on first mixed and 0, 0, 0, 2 on first inward releases. One active recording (157013) ended before any visual stop. Exclude it from stop metrics. For one mixed and two inward stops per player the final 500 ms window continued beyond the recording. Reissue the same held command through the remaining intervals for motion grading and check the observed portion. Travel sums the five-axis Euclidean step lengths in degrees. Peak excursion outside the componentwise start-to-end range fell .512 to .423° and .263 to .251°, though p90 rose in both groups.

There were 11 mixed and seven inward clamps. Two came before a temporary gap resolved, on 157011 and 154612. The former was the first divergence of the group, on exchange 23. The second impact moved from 443.3 to 445.0 ms with upward speed 116 to 98 mm/s. Rise fell from 45.25 to 43.59 mm, crossing the 45 mm criterion. Expiry came on exchange 44. The other interruption kept a zero. No other powered score changed. First differences were sometimes much earlier than the final clamp in later drops owing to prior learning and posture.

Common active windows saw rapid measured turns stay at 14 on mixed and rise 9 to 10 on inward. Rapid command changes rose 50 to 52 and 19 to 20. Median measured speed stayed 17.49°/s on mixed and rose 18.12 to 18.19 inward. Jerk per speed went from 522 to 522 and 529 to 536 s⁻². Smoother entry to a hold does not ensure smoother play. This observation-age rule depends on regular 30 Hz reads and cannot guarantee braking on an unexpected shutdown.

In a disposable checkout with output files absent run `python -m scripts.continual.camera_brake G PANEL` for groups 0–3 and panels mixed and inward, then `python -m scripts.continual.camera_brake_score` in the CL1587 environment. Recorded CPU 233.16 seconds for active play and 32.99 for final scoring. The initial scorer assumed every activation had a recorded stop. No active simulation changed after correcting that assumption.
