# Recovering the ball near the table bounce

The shared 134° wrist and fixed left camera estimated the incoming ball more precisely after a change to the table tracker. On the [TT1175](../tt1175_camera_controls/README.md) historical starts, the player earned **25 of 32** possible returns against 23 with the original tracker. Both reached the four-return cutoff five times. Three starts improved, two regressed and three tied. The comparison is too small and too heavily capped to establish a streak advantage.

| Historical launch | Original | Revised |
|---|---:|---:|
| 8205 | 4 | 4 |
| 5167 | 1 | 3 |
| 14293 | 4 | 4 |
| 12404 | 2 | 4 |
| 4830 | 0 | 4 |
| 13355 | 4 | 1 |
| 6910 | 4 | 4 |
| 13260 | 4 | 1 |

## What the camera saw

Inspecting 8205 and 4830 exposed two problems. TT29 marks a component as clipped when its bounding box is long and thin. A fully visible sphere can produce that shape near the edge of a wide lens. At other times the wrist really does lose the ball while the left camera retains it.

The [revised readout](../../scripts/experimental/tt1265_oblique.py) estimates an ellipse's image bounds from its area and viewing angle. It accepts elongated sightings away from the image border, corrects perspective with TT1050 and uses TT1061's 8 mm ray separation limit. If the pair fails, it projects the carried TT37 rebound forecast onto the current left ray from 40 ms before to 155 ms after the predicted turn. It rejects a disagreement over 25 mm. These are engineered gates. A partial occlusion inside the image can still bias the estimate. The previous flight and motor models, TT1110 orientation, moving mass, lens and corrected neck all remained in place.

The [matched replay](matched.json.gz) rerendered the original point commands on the first playable approach of each start. The original estimates matched their tapes exactly. All three trackers returned estimates on all 135 incoming ticks in the TT1176 window. Each cell below gives the median and 90th percentile of Euclidean error.

| Tracker on identical observations | Position in mm | Velocity in m/s |
|---|---:|---:|
| TT1175 | 6.92 / 52.70 | 0.125 / 1.398 |
| Perspective, ellipse and ray checks | 4.57 / 48.07 | 0.086 / 1.164 |
| Also project onto the left ray | 3.89 / 23.16 | 0.077 / 0.501 |

With the revised tracker driving the arm, the corresponding errors were 3.78 / 22.71 mm and 0.077 / 0.550 m/s. The initial ball trajectories were identical through the compared ticks, though the arm could move differently. Only eight approaches contribute these correlated ticks. Later shots may diverge. The [run](../../scripts/experimental/tt1266_oblique_pilot.py) uses synchronized 30 Hz RGB and 60 Hz joint control. Each player started from the TT937 motor and carried its own public-outcome updates through the eight capped starts. Evaluator ball state never enters control. The [review](../../scripts/experimental/tt1267_oblique_review.py) checks the starting motor, state continuity, command bounds, public scores, opening events, hardware and matching optical inputs. It does not independently resimulate the revised games.

## Bouncing and reuse

The revised `CameraPlayer` has the [shared player's interface](../../scripts/experimental/so101_shared_camera.py). Only the paired table readout changes. After loading the ending table memory, both [TT1150 geared replays](drops.json) reproduced every RGB digest, command, outcome and final bounce memory over 420 controls each. Wrist alone earned 21 and left plus wrist earned 22. Table memory was unchanged across each replay. These are historical reproductions.

[TT1269](../../scripts/experimental/tt1269_oblique_replay.py) separately rerendered two selected table games through the public `CameraPlayer` instead of the pilot's TT1175 harness. It reproduced [all 628 commands](api.json), RGB digests, events, placements and ending table memories on 4830, which improved from zero to four, and 13355, which declined from four to one. The bounce memory stayed fixed.

[Protocol](protocol.json) · [Results by start](summary.json) · [Second historical panel](../tt1268_oblique_prefix/README.md)

Run from the repository root to verify the saved evidence.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1267_oblique_review
taskset -c 4 .venv/bin/python -m pytest -q tests/test_tt1265_oblique.py
```

To rerender separately, run `taskset -c 4 .venv/bin/python -m scripts.experimental.tt1266_oblique_pilot run` in a clean output directory containing only this protocol under the same repository-relative path. The runner refuses to replace the matched tape.
