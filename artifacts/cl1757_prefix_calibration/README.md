# CL1757 · Matching optical calibration exposed a benefit and its cost

**Keep the original player.** Teaching an additional decision from earlier camera observations earned 163 returns against 158 when omitting those lessons on 24 complete starts. Both players carried identical ordinary optical statistics at every restart. Two direct saves and no direct losses. The advantage fell to one return without the strongest launch. The original unrestricted controller earned 175.

[Protocol](PROTOCOL.md) · [Transfer rule](../../scripts/continual/prefix_calibration.py) · [Screen](screen.json) · [Native games](games.json.gz) · [Scores and interventions](results.json) · [Independent witnesses](witness.json) · [Tests](../../tests/test_prefix_calibration.py) · [Hashes](files.sha256)

## Which observations persist?

In [CL1751](../cl1751_track_age/README.md), winning extra replies changed the optical statistics used on later starts. Here the original scalar gain still updates after every labeled arrival within a game. At the next start, carry only the statistics through the first cue with at most four consecutive inward readings. Include its later optical label if available. The change is possible only on short histories. If no cue qualifies, retain everything. Keep this boundary even if the movement stayed ordinary.

Both protected players also learn to choose between the ordinary optical revision and replacing it with the newer observation. Only the early learner receives extra lessons from the first four inward readings on long follow-ups. Each actor's separate decision model retains all of its own eligible lessons. No hidden setup information, other player's memory or simulation search enters the controller. CL908's assisted camera cue, practiced direct five-joint motor, native recovery and TT2260 opponent remain unchanged.

### Public archive screen

[Screen code](../../scripts/continual/prefix_calibration_screen.py). Use original observations in order. The ordinary scalar multiplies a weighted change in the forecast. Compare first three coordinates to a later observed arrival in units of 30 mm, 30 mm and 10 ms and average their absolute errors. Each test prediction precedes the current label. Retained weight is the fraction of the sum of squared scaled forecast changes kept for fitting the scalar. Exclude the ridge prior from this fraction.

| Original games | Labels kept | Weight | Short histories | Full gain | Protected | Reset per launch | Zero | Unit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL930 | 135/199 | 90.36% | 19 | .620 | .605 | 1.727 | 2.549 | .509 |
| CL914 | 103/137 | 86.56% | 12 | .582 | .596 | 1.358 | 2.054 | .538 |
| CL1102 | 119/139 | 99.98% | 6 | 1.375 | 1.363 | 2.929 | 5.255 | .963 |

CL930's first five gave .995 full, .943 protected and 1.660 reset. The unit gain won all three optical comparisons. The screen required preserving the ordinary gain's accuracy within 25%, beating reset, retaining half the labels and reconstructing identical durable statistics on both CL1751 trajectories after each of their 19 starts. All passed. CL914 and CL1102 are transfer checks on archived observations.

## Complete native games

[Player and runner](../../scripts/continual/prefix_calibration_native.py) · [Audit](../../scripts/continual/prefix_calibration_score.py)

Use the full CL930 schedule in order. All three earned 15 on the first game and 38 over five. One immediate failure each. The two protected arms each encountered one opponent miss. Preserve the count through that miss and award zero for the new serve. No alternate opponent selection. Only an arm fault terminates the run. These are inspected development games in simulation.

| Learning history | Legal / offered | Median | Terminal faults after contact | Rapid measured turns / s | Measured RMS rad/s | RMS jerk / speed s⁻² |
|---|---:|---:|---:|---:|---:|---:|
| Original carry | 175/199 | 4 | 9 | 3.590 | 1.142 | 944 |
| Protected with early lessons | 163/187 | 5.5 | 5 | 3.496 | 1.120 | 953 |
| Protected without early lessons | 158/182 | 4.5 | 8 | 3.483 | 1.121 | 954 |

The two protected actors first changed commands on only five starts. Both had exactly the same gain at each changed write. A later loss is a change in the remainder of the rally and can reflect new ball trajectories and opponent placements.

| Launch | First changed stroke | With early lessons | Without | What happened immediately |
|---|---:|---:|---:|---|
| 8443 | 8 | 7 | 7 | Both failed |
| 9405 | 14 | 16 | 13 | Saved |
| 10765 | 5 | 6 | 8 | Both legal |
| 5061 | 3 | 6 | 2 | Saved |
| 10543 | 5 | 4 | 4 | Both failed |

The same two saves were already seen in CL1751. Against original, the protected early learner gained 14 and displaced 26, leaving −19 without the best gain. Against unrestricted teaching on the first 19, protection earned 123 vs 127. Original scored 135 on that prefix and protected omission scored 118. The extra learner's net benefit over omission survived protection, but both players shared its cost. On 9817, 4305 and 10511 the original earned 20, 16 and 11 against 15, five and eight for each protected player. Neither protected actor substituted a raw forecast in those games. Stopping persistence whenever a change is possible discards evidence on games where nothing was requested.

Command variation per second was 5.57, 5.48 and 5.52 respectively. Measured velocity variation per second was 33.58, 33.03 and 33.18. Rapid turns count another reversal on that axis within three reads using adjacent magnitudes above .001. No rapid command turns. The early learner moved more slowly than original. Speeds and trajectories differed. Rapid measured turns rose slightly against omission.

## Learning and direct use

[Measurement code](../../scripts/continual/prefix_calibration_use.py). Protected early accumulated 161 competition lessons against 20 for omission. Both retained the same 135 scalar labels including 15 short histories and exactly the same sufficient statistics. Numerator 1180.220, denominator 1255.829 including one prior unit, final gain .939793. These labels included 13 eventual faults for early vs 15 for omission. The changed action can affect the fate of the shot after its common visual evidence. Missing observations could break equality on a different run.

Early also learned from 52 temporary labels and omission from 47. The retained fractions of squared optical change were 92.73% and 63.44%. Carrying every label of the realized histories would instead end at gains .951882 and .926383. This calculation holds all previous actions fixed.

At each actual short cue, change the gain used for that decision while holding the earlier movement and competition fit fixed. Recompute both the selection and the bounded writes up to eight reads after that decision. Compare the cumulative reference, measured in units of 2π/4096 rad. These counts measure changes in the commanded reference. Each player encountered 20 such decisions.

| Gain substituted | Early changed writes¹ | Early changed choice | Early ≥1 count | Omission changed writes¹ | Omission ≥1 count |
|---|---:|---:|---:|---:|---:|
| Every previous label carried | 13 | 1 | 2 | 17 | 5 |
| Reset at launch | 15 | 8 | 13 | 20 | 18 |
| Hold launch gain | 16 | 2 | 3 | 20 | 4 |
| Zero | 16 | 15 | 16 | 20 | 20 |
| Unit | 16 | 4 | 14 | 20 | 17 |

¹ Number of opportunities where at least one command changed. The median peak reference change for early was 5.00 counts on reset and .22 when carrying all labels. These probes isolate calibration use without changing the actual camera histories.

## Reproduction and limits

Reissued 74,872 public commands including prior controls. Reuse required the same launch and every issued command through termination on the recorded observations, with exact references and public receipts. All uncovered games restarted from launch with active cameras. [Independent native replay](../../scripts/continual/prefix_calibration_replay.py) verified all 15 new games, 14,033 joint samples, event and placement digests and counts. No independent fresh qualification, real-time or hardware evidence.

One thread. CPU seconds including startup were 5.22 for two screens after correcting the logged live sample count, 271.07 for active play, 11.01 for scoring, 164.94 for physical replay and 2.30 for seven tests. Total 454.55 before rounding, excluding brief inspections and hashes. Use committed data for tests, a disposable checkout without generated data files for regeneration. CPU cutoffs can change completion on other machines.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1757_prefix_calibration/files.sha256
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_prefix_calibration.py
# Regeneration
taskset -c 4 .venv/bin/python -m scripts.continual.prefix_calibration_screen
(ulimit -t 433 && taskset -c 4 .venv/bin/python -m scripts.continual.prefix_calibration_native)
taskset -c 4 .venv/bin/python -m scripts.continual.prefix_calibration_score
(ulimit -t 231 && taskset -c 4 .venv/bin/python -m scripts.continual.prefix_calibration_replay)
```
