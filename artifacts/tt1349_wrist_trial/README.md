# Looking past the gripper with one moving camera

Changing the arm's waiting posture brought the wrist tracker an earlier look at some deliveries. The revised player earned **three legal returns across four historical starts**, up from two. Every run ended before its cutoff. This was a development check on the same four starts used to choose the posture.

| Measured start | Original | Roll alone | Earlier rebound fit | Both | Practiced posture |
|---|---:|---:|---:|---:|---:|
| 5591 | 0 | 0 | 0 | 0 | 1 |
| 12188 | 1 | 1 | 1 | 1 | 1 |
| 11025 | 1 | 1 | 1 | 1 | 1 |
| 6014 | 0 | 0 | 0 | 0 | 0 |

## Why the wrist struggled

[TT1345](../../scripts/experimental/tt1345_wrist_history.py) reissued all 626 controls of the four [TT1170 wrist games](../tt1170_shared_streaks/README.md). All image hashes and native events matched. The [public observations](../tt1345_wrist_history/observations.json.gz) contain orange silhouettes and camera poses calculated from encoders and the learned TT1110 orientation. [Evaluation labels](../tt1345_wrist_history/grades.json.gz) remain separate.

The blade touched only two of six incoming deliveries. Both contacts scored. All four losses involved a missed contact. In the [incoming window](../tt1345_wrist_history/summary.json), the tracker supplied 68 estimates across 103 control ticks. On the second delivery of 11025 it supplied zero of 16. The orange component went missing for ten consecutive exposures from ticks 154 to 172 and reappeared as a single pixel. At other times several sightings were needed to initialize a flight estimate. The gripper obscures part of the approach in the ready image. Visibility, viewing angle and time to move can all change with posture.

## How the posture was chosen

[TT1347](../../scripts/experimental/tt1347_wrist_panel.py) tried a 0.18 radian wrist roll, the [TT1123](../tt1123_wrist_phase/README.md) rebound estimator previously used with a 57° lens, and their combination. All three repeated the original scores exactly. These runs stopped at three legal returns or an arm fault.

[TT1348](../../scripts/experimental/tt1348_ready_practice.py) then compared fourteen waiting postures, each using the same 70-control opening of all four assignments with the new arm commands and no stroke. The selection used only whether a ball component appeared in each of thirteen 30 Hz wrist exposures from ticks 44 to 68. It favored the best minimum count across openings, then total sightings, then smaller joint motion. The [winner](../tt1348_ready_practice/pose.json) added **0.15 radians of pan and 0.15 radians of wrist roll** from the ready reference. It achieved 51/52 detections with a minimum of 12/13. The original posture achieved 38/52 with a minimum of 1/13. A one-pixel sight counted as visible. Several such detections give very little information about distance.

The first process stopped at its CPU guard after eleven postures. Their printed minimum and total counts are transcribed in the [continuation protocol](protocol.json). [TT1349](../../scripts/experimental/tt1349_wrist_trial.py) completed the last three postures and rerendered the winner before playing. A [further rerender](visibility.json) reproduced the original pose and both tied alternatives from the first process. The other eight summarized counts from the first process were not independently repeated.

## What changed during play

The [shared API](../../scripts/experimental/tt1349_wrist_api.py) uses the practiced pose only for wrist-only table preparation. It leaves the active stroke, paired-camera play and bounce routines in place. The closed-loop test used the original tracker and the same `Look` motor through the TT1347 harness. No outside RGB was provided during practice or play. All runs used the same simulated corrected grip, 134° optics, TT1110 orientation previously fitted with stereo, 30 Hz wrist images, 60 Hz encoders and joint control, and TT478 partner. Each branch restored its corresponding original TT1170 pregame motor and accepted only public scores. No motor changes passed between assignments. The practiced variant stopped at two legal returns or an arm fault. The [review](../../scripts/experimental/tt1349_wrist_review.py) checks source hashes, initial motor, command limits, opening events, legal awards and matching physical ball trajectories through the compared first approaches.

| Across four matched first deliveries | Original | Practiced posture |
|---|---:|---:|
| Incoming exposures with a detection | 29/34 | 29/34 |
| Incoming control ticks with an estimate | 55/70 | 67/70 |
| Median position error on available estimates | 13.23 mm | 20.54 mm |
| Median velocity error on available estimates | 0.140 m/s | 0.319 m/s |

The 52 early practice exposures and the 34 incoming play exposures cover different windows. The additional estimates did not bring a precision gain. The median errors above use different available subsets. One recovered return on reused starts gives little evidence about new starts or long streaks.

[Score and optics report](summary.json) · [First comparison protocol](../tt1347_wrist_panel/protocol.json) · [Posture practice protocol](../tt1348_ready_practice/protocol.json)

Run the saved checks from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl
taskset -c 0 .venv/bin/python -m scripts.experimental.tt1349_wrist_review
taskset -c 0 .venv/bin/python -m pytest -q tests/test_tt1349_wrist_trial.py
```

To rerender every practice candidate against the saved counts, run `taskset -c 0 .venv/bin/python -m scripts.experimental.tt1349_wrist_trial verify`.
