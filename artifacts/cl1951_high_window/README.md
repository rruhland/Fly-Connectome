# CL1951 · Meet a high ball in front

**Keep the existing player.** A learned high forehand returned two previously untouched balls on 113 matched CL914 follow-ups. It displaced two previous wins. Neither save survived both small height changes. The learner that kept adding observations changed one decision and no awards. The [decision gate](EVALUATE.md) stops before CL1102.

[Initial plan](PROTOCOL.md) · [Scores and pins](results.json) · [Paired evidence](panel_914.json.gz) · [Checksums](files.sha256)

![Every early pan decision and its three height checks](paired.svg)

## What changed

Earlier practice found possible contact farther forward on the incoming path, but the shoulder fell behind on long reaches ([CL938](../cl938_reach_margin/README.md) through [CL940](../cl940_motion_limits/README.md)). [CL1811](../cl1811_contact_rethink/README.md) changed existing movements on 16 previous high losses and made no new nominal return. In the CL914 games eight terminal failures were above 1.20 m in the assisted forecast. Each had more than 20 reads from receipt of the preceding award to the first incoming packet. That observation motivated starting shoulder motion before seeing the ball reverse.

The [teacher](../../scripts/continual/high_window_fit.py) fitted impact angles, approach time, angular velocities and intended departures on 2,774 assisted CL909 forecasts, nearby synthetic forecasts and reflections. These are practice inputs, not independent offers. The fit probes the optical body model and uses the normal speed of a rigid contact patch including rotation. The [learner](../../scripts/continual/high_window_player.py) combines 48 nearby examples on the same side using local linear regression. It emits bounded joint rates with a common smooth transition into the drive. No teacher search, backpropagation or simulation state in control.

After 16 reads without an inward packet, [the early preparation](../../scripts/continual/high_window_control.py) opens the shoulder by up to .47 radians. If the first inward packet arrives at least 23 reads after the previous award, use its third subsequent reading to estimate the later cue. Predict from 141 CL909 examples. Start pan if the estimated height exceeds 1.23 m and lateral magnitude exceeds .19 m. At the cue use the new drive only if the height exceeds 1.18 m and displacement toward the chosen side exceeds .09 m. Otherwise return to the ordinary CL908 movement, correcting for preparation. Commands respect the ordinary fourth-read optical revision. The assisted cue forecasts position and velocity at y = −1.53 m.

## Matched return experiment

All 113 [CL914](../cl914_stroke_replication/README.md) follow-ups in order. Start four reads after the earlier recovery trigger. Advance the original or changed arm with native speed, torque and clearance checks to the same cue. Keep the earlier award, opponent trajectory and optical observations fixed. Place the reached arm state in the matched physical incoming cut. Test nominal and ±1 mm incoming height at the cue with unchanged actions. Stable requires three legal returns. These are correlated interventions. All arms used the same preexisting optical update history. Carried and reset refer to new packet-to-cue examples available from previous offers.

| Player | Touch | Legal | Gained / lost | Stable | Legal above 1.20 m / 44 | First six starts / 15 |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 100 | 89 | 0 / 0 | 84 | 36 | 9 |
| Fixed after practice | 103 | 89 | 2 / 2 | 83 | 37 | 8 |
| Carry examples | 103 | 89 | 2 / 2 | 83 | 37 | 8 |
| Reset each game | 103 | 89 | 2 / 2 | 83 | 37 | 8 |
| Earlier 1.22 m threshold | 103 | 88 | 2 / 3 | 82 | 36 | 8 |
| Begin at first inward reading | 100 | 85 | 0 / 4 | 81 | 33 | 8 |
| Always rejoin ordinary strike | 97 | 85 | 0 / 4 | 80 | 33 | 8 |

Fixed changed 72 preparations and started pan on eight. Seven continued to the new drive. Of those seven, ordinary won four, the new drive five and rejoining ordinary after preparation one. Both new awards required earlier shoulder motion under these controls. On starts 6 and 22 the ball contacted 64.3 and 65.8 mm from center on a 76 mm face. Both had negative lateral positions at the cue. Both won at +1 mm and failed at −1 mm. The ordinary movements failed nominally on both.

The losses had different causes. On 5/1 the 1.237 m estimate became 1.093 m at the cue. The arm withdrew too late. It touched the edge and sent the ball backward. On 21/3 the forecast was high but only 14 reads separated initial observation and cue, versus 23 and 22 on the saves. Contact radius moved from 30.3 to 66.2 mm and forward speed fell from 3.75 to 2.48 m/s. Both earlier wins had been stable and the new movement failed all three heights on each. Improve ability to withdraw from preparation and test useful remaining time before taking over.

The updating readout appended 100 labels, changing 92 predictions relative to fixed. It stayed out of 7/12 when its height estimate changed from 1.251 to 1.226 m. Both responses stayed legal at every test height. Reset changed 35 predictions and no movements. No observed gain from updating.

The [audit](../../scripts/continual/high_window_audit.py) reconstructed 791 candidate sequences on public observations and checked 723 distinct native motion and height combinations. No preparation guard failures. On equal windows per arrival from recovery through at most 46 reads after the cue, measured RMS speed rose 1.150 to 1.199 rad/s and rapid turns rose 3.546 to 3.772/s. A rapid turn repeats a reversal within three reads with magnitudes over .001. Measured jerk divided by speed rose 902 to 923 s⁻², issued 1,043 to 1,250. Issued rapid turns rose from zero to .005/s. Median fixed preparation and drive computation was .40 ms per entire query excluding the original movement and physics.

## Earlier diagnosis and calibration

Using the [isolated native paths](paths.json.gz) and the correct direction in advance, an [offline fit](geometry.json.gz) compared both pan directions. The [native diagnostic](pilot.json.gz) tried eight movements per condition, counting a shot if any one succeeded. On six CL909 high losses, the earlier shoulder with forward pan solved five, four stable. Opposite pan also solved five, four stable. On eight CL914 high losses, forward solved two, neither stable, opposite zero. Starting forward only at the first inward packet solved none on either set. These tests informed development. The learner never sees these privileged trajectories.

The [practice screen](practice.json.gz) explored relative timing and later optical revisions on CL909. The [calibration pass](calibrate.json.gz) used all 159 follow-ups, leaving out each game from the early predictor only. The acquired forehand still used practice around those observations. With the 1.22 m threshold, starting early gained two and lost one, 135 → 136. Removing the lag allowance lost three instead. Starting at either the first or fourth inward reading gave 122. The false activation motivated the 1.23 m threshold before the paired test.

This measures the next return on historical observations. Changes would redirect the next ball and could change the camera view and later recovery. No complete match, opponent qualification, streak, fresh transfer, hardware or standard-player claim. No CL1102 scoring.

## Verification

Use the table-tennis revision in the plan with the files listed below. The newer d12f21f8a also preserves these inputs. A filename collision during development was corrected by restoring the byte-identical CL125 source and naming the new file high_window_player.py. Practice and calibration reruns reproduced all numeric records except timings and pins. Restarted the partial panel without changing its policy. Twelve tests passed including two legacy CL125 checks. About 296 CPU seconds including native runs, the interrupted run, repeats, scoring and tests, excluding brief inspections. Usage unknown.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
sha256sum -c artifacts/cl1951_high_window/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_high_window_player.py tests/test_high_window.py

# For regeneration only, with just PROTOCOL.md and EVALUATE.md in the new artifact directory.
for part in paths geometry native fit practice calibrate panel audit chart
do
  taskset -c 3 .venv/bin/python -m "scripts.continual.high_window_$part"
done
```

Timing records affect hashes. Use the committed files for integrity checks.
