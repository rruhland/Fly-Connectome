# CL1665 · Smoother recovery through complete games

**Keep the ordinary player.** Across 24 complete starts the original earned 113 returns. Updating and fixed recovery each earned 119. Removing the largest paired gain leaves losses of 16 and five respectively.

The first 12 starts earned 37 returns with the original controller, 33 with a learned response and 46 with a fixed response. The fixed projection gained eleven on the very first game and lost two on another. The learner gained one and lost five. Every version opened successfully and finished with median two. Smoothing after the strike cut rapid measured turns in the opening window from 76 to 18 with learning and 19 without.

[Protocol](PROTOCOL.md) · [Extension](EXTENSION.md) · [Controller](../../scripts/continual/inertial_release.py) · [Native play](../../scripts/continual/inertial_release_native.py) · [Continuation](../../scripts/continual/inertial_release_extend.py) · [Scoring](../../scripts/continual/inertial_release_score.py) · [Tests](../../tests/test_inertial_release.py) · [First games](trials.json.gz) · [Later games](extension.json.gz) · [Results](results.json) · [Hashes](files.sha256)

## What changes at recovery

[CL1655](../cl1655_return_curve/README.md) and [CL1659](../cl1659_curve_retention/README.md) changed the stroke itself. The next opponent landing moved, displacing previous wins. [CL916](../cl916_smooth_recovery/README.md) filtered the trip back to the initial reference and lost 17 returns. Here the original direct motor and optical revision still control the whole approach. When the existing player sees an outgoing ball or receives a public award, it starts a new movement from its measured motion and the last two writes. A new incoming cue takes precedence.

At 60 Hz fit the next encoder displacement on two predictors per joint, the error from the newly issued reference and the preceding measured displacement. Accumulate the two-by-two normal equations from ordinary, already delivered observations. Regularize toward immediate rigid tracking. For the fixed control keep that initial response while still using current velocities, errors, commands and references. This is a response assumption inside the player. Both players move the same native arm.

A direct linear transform maps this state and the remaining distance to five simultaneous rate sequences. It minimizes predicted measured jerk, changes in command acceleration and command energy subject to the original return displacement. Use the same duration rule and limits in both variants. Mix each joint toward constant speed where needed to respect the rate cap, then project reference positions to the existing limits. The calculation uses no simulated contacts or future cue times.

Repeat [CL914 carry](../cl914_stroke_replication/README.md) with active cameras and the TT2260 reactive opponent. The acquired CL908 motor retains its original training assistance. Each variant starts each game with the *original* earlier optical evidence and updates vision within that game. The adaptive arm alone carries its own learned joint response between game starts, including into the extension. Count legal arm replies after the zero-credit serve. Only an arm failure ends a run. Gains and losses compare streak depths at the same start. Later arrivals can differ.

## Why small early differences matter

On start 3507 in the extension, the ordinary player earned nine returns, the learner 14 and the rigid projection four. Compare arm landing locations with the original at each common legal return. The simulation resolved the following differences in the table plane.

| Return depth | Updating displacement | Fixed displacement |
|---|---:|---:|
| 1 | 0 | 0 |
| 2 | 3.52 nm | 3.83 nm |
| 3 | .419 µm | .453 µm |
| 4 | 7.12 mm | 1.48 mm |

These are numerical distances in deterministic simulation, far below useful physical precision at first. The comparison already includes repeated recovery interventions and reactive opponent feedback. It cannot assign the later divergence to any one earlier difference. Exact replay alone would give little assurance that a long gain survives a small disturbance. For a later robustness test, perturb the same public movement on both sides of its nominal setting and count how often the gain survives against matched ordinary starts.

## Cutoff and completion

The first protocol covered indices 0–11. After observing through index 7 we locked the extension through index 23 with the same settings. The CPU stopping rule yielded nine further matched starts and a single adaptive run at index 21. That run made 30. Its length took the process over its target before the fixed counterpart could start. The [cutoff report](results.json) includes the first 21 matched starts and counts the unmatched run separately. The [completion](COMPLETION.md) then filled every remaining role in order from its own prior observations. The same controller continued unchanged. See [runner](../../scripts/continual/inertial_release_complete.py), [remaining tapes](completion.json.gz) and [complete report](full.json).

| Matched starts | Original | Updating | Fixed response |
|---|---:|---:|---:|
| Initial 12 | 37 | 33 | 46 |
| Next nine | 56 | 45 | 50 |
| At cutoff, 21 | 93 | 78 | 96 |

The last three matched starts added 20, 41 and 23 respectively. The adaptive player's 30 on one of them compared with eight ordinary and eleven fixed. Across all 24 it gained 28 awards and lost 22 against original. The fixed response gained 24 and lost 18. These overlapping development histories provide no evidence for qualification or hardware readiness. They do not isolate the value of carrying optical learning independently across a new schedule.

The median stayed three across all players. Everyone reached two, three and four awards on 20, 13 and 11 starts. Seven reached eight on original, four updating and seven fixed. The learner lengthened three games and shortened six vs original. Against fixed it gained and lost 29 apiece. Every game ended on arm failure. No opponent fault or alternate selection occurred. Fixture contacts ended three original, two updating and three fixed.

## What the arm learned

On identical adaptive histories, compare each next displacement before updating across the five joints. Mean absolute errors in milliradians from first cue onward were 1.610 updating, 1.760 resetting per game and 10.297 rigid. Across 2,486 recovery writes they were 2.711, 3.322 and 32.725. During the first twelve reads after each opening cue the order reversed between carried and reset, 1.626 vs 1.161. Reset here is a prediction comparison only.

| Movement | Original | Updating | Fixed |
|---|---:|---:|---:|
| Opening command variation, mean | 10.56 | 6.30 | 6.93 |
| Opening measured velocity variation, rad/s | 58.15 | 39.48 | 40.28 |
| Opening rapid measured turns, total | 162 | 34 | 42 |
| Full game rapid measured turns per second | 3.376 | 1.230 | 1.333 |
| Full game rapid command turns, total | 0 | 2 | 7 |
| Full game measured RMS speed, rad/s | 1.113 | 1.060 | 1.058 |
| Full game RMS measured jerk / speed, s⁻² | 944 | 626 | 657 |

Match one read before the opening cue through the read before the earliest next cue. Pool full games by interval. Turns require adjacent opposite changes above .001 and rapid means another on that joint within three reads. Both arms slowed. Every first landing and second public cue matched. No common second landing moved over 1 mm. Of 11 common fourth landings, nine updating and ten fixed moved over 1 mm.

All recovery triggers used outward optical readings. None were interrupted. The fixed player on 7377 began recovery after contact at step 666 and before separation at 667. A public outgoing cue cannot guarantee clearance. The earliest gap from last separation was zero steps updating. The rate bound required mixing on seven of 119 adaptive and 94 of 120 fixed recoveries. Three and eight paths respectively needed position clipping.

## Verification and cost

Every intervention command was reissued from public observations. Independent native replay verified the first 24 intervention games. A separate [post hoc check](../../scripts/continual/inertial_release_replay.py) reproduced every measured joint read, native event digest and placement on the [30-return game](witness.json) at index 21. The other 23 intervention games lack independent native replay.

Single-core CPU seconds were 324.69 initial, 358.14 extension including shutdown, 101.87 completion and 51.98 separate replay. The extension exceeded its 350 target during the last long game. Scoring cost 10.93 and 10.23. Earlier diagnostic scores and test subsets cost 31.54. Final nine tests cost 2.06. Total 891.44 excluding brief inspection and hashing.

## Reproduction

From the repository root, run against the committed data. For regeneration use a disposable checkout without the generated traces, results and witness. The CPU cutoffs may leave a different final prefix and replay count on another machine.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1665_inertial_release/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_inertial_release.py
# Regeneration only
(ulimit -t 405 && taskset -c 3 .venv/bin/python -m scripts.continual.inertial_release_native)
(ulimit -t 350 && taskset -c 3 .venv/bin/python -m scripts.continual.inertial_release_extend)
taskset -c 3 .venv/bin/python -m scripts.continual.inertial_release_score
taskset -c 3 .venv/bin/python -m scripts.continual.inertial_release_complete
taskset -c 3 .venv/bin/python -m scripts.continual.inertial_release_complete score
taskset -c 3 .venv/bin/python -m scripts.continual.inertial_release_replay
```
