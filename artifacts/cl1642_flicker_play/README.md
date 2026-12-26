# CL1642 · One recovered position cannot guarantee the next observation

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/flicker_play.py) · [Scoring](../../scripts/continual/flicker_play_score.py) · [Figure](../../scripts/continual/flicker_play_plot.py) · [Results](results.json) · [Tests](../../tests/test_paired_position.py)

**Reject the [paired-position brake](../cl1640_paired_position/README.md). With repeated detection loss it entered three holds after large final commands. The [CL1613 cap](../cl1613_camera_brake/README.md) avoided all three and preserved every score here.** Neither approach scored when vision flickered or disappeared for three successive exposures.

![Comparison of commanded and measured wrist pitch during a one-frame recovery](wrist.svg)

At 300 ms in 164231, the arm choosing from paired positions changed its wrist pitch request by eight counts. The capped arm changed by four. Both had identical placements, camera histories and motions up to that choice. At the next exchange both had to hold. The measured arm kept moving and oscillated. Over the next 500 ms travel was 1.77° vs 1.55°. These are simulated dynamics. One trace cannot establish the magnitude on a physical arm.

## What was hidden

The four installation geometries and actuator families were reused. New launches varied initial height, spin, direction and rebound, with two exposure schedules. Four releases per setup cycled the order of normal vision, one missing side detection, a missing detection followed by an available opportunity then another loss, and three consecutive missing detections. Each setup ended with a held control. Starting at the first side stamp ≥200 ms, remove just the assigned center from the detector output. Each player lost 22 actual marks of the scheduled 24. The first assigned mark on 164211 and 164212 was already missing. Do not interpret this as a physical occlusion rate. Wrist, face and time evidence remained unchanged up to each first different action.

| Player | Hits | Scoring drops / pairs / triples / four | Large final changes / observed stops | Rapid measured turns | Median travel ° |
|---|---:|---:|---:|---:|---:|
| Original CL1530 | 13 | 8 / 2 / 2 / 1 | 8 / 14 | 18 | 1.570 |
| CL1613 cap | 13 | 8 / 2 / 2 / 1 | 0 / 14 | 13 | 1.383 |
| CL1640 paired | 13 | 8 / 2 / 2 / 1 | 3 / 14 | 17 | 1.361 |

Every player activated on 15 of 16 drops and no held control. Each scored seven hits in four normal cases, six with one missing mark and zero in each of eight remaining drops. These categories used distinct launches. Every matched offer tied across players. Powered hits count consecutively after the first impact, at >50 mm/s upward and ≥45 mm rise before expiry. The first offers earned 1, 1, 0, 0. Peak post-stop travel was 2.681° throughout.

At five imminent stops, the returned pair allowed a pitch change exceeding four counts. Two recovered. The other three went into a hold from seven counts on 164203 and eight on 164211 and 164231. The first followed divergence in an earlier offer. Both eight-count failures directly followed the first different command of their session. The motion and stop cost are real effects within this simulation, with no general safety claim. Preserve the original expiry and keep the stricter brake in future comparisons.

Reissue each player at all 1,500 reads from saved observations and release evidence, checking actions, timing and contacts. Also independently replay every actuator history inclusive of preparation. In the CL1616 environment run `python -m scripts.continual.flicker_play G MODE` for groups 0 through 3 and modes base, cap and paired in a copy without generated outputs. Run `python -m scripts.continual.flicker_play_score G` for each group, repeat without arguments and generate the chart with `python -m scripts.continual.flicker_play_plot`. Recorded CPU 328.69 s. No changes to live arm software.
