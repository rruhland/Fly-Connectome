# CL1940 · Prepare the elbow before the return direction is known

**Keep the ordinary player.** The matching early preparation converted all ten targeted failures into stable returns, including six untouched balls. That result uses the correct side in advance. Predicting the side from the outgoing ball gave four stable saves, one fragile gain and 17 displaced wins. A useful new reach is available if the preparation and recovery cost can be reduced.

[Plan](PROTOCOL.md) · [Evaluation](EVALUATE.md) · [Direction study](READOUT.md) · [Native evidence](panel.json.gz) · [Scores](results.json) · [Hashes](files.sha256)

![Low-ball contacts beside full-panel costs](contacts.svg)

## Can the player keep both options?

[CL1935](../cl1935_stroke_phase/README.md) showed that the camera can identify the direction of a large gap. Moving late gave little travel along that direction when shoulder and elbow were against their lower bounds. [CL1115](../cl1115_recovery_clock/README.md) had found solutions from recovery by supplying the eventual target much earlier. Can an early shared movement use only visible information, turn at the right time and still return ordinary shots?

The [practice generator](../../scripts/continual/posture_reserve_teach.py) starts with nine CL909 low lateral forecasts. Include each original and 35 perturbed estimates, then mirror the set, giving 648 teaching inputs. The teacher fits a connected family of front impacts by bounded numerical probes of the existing optical arm and flight models. It penalizes face depth, offset, exit velocity, excess travel, joint limits, table overlap and distance from a common posture on each side. Store [angles, drive velocities and contact offsets](bank.npz). The [readout](../../scripts/continual/posture_reserve.py) uses a local linear combination of 48 examples within a side and generates bounded joint rates. No per-shot fitting against physics, backpropagation or future inputs.

## Practice informed the change

[Receipt pilot](pilot.json.gz) · [Earlier practice](practice.json.gz)

On the nine low practice cues, the original player touched three and returned one. Starting the new movement at the ordinary cue touched none. Start opening the shoulder and elbow on receipt of the prior legal return and begin turning on the first incoming reading. With zero, one and two ticks of terminal lag compensation the arm touched nine, eight and eight respectively, winning zero, zero and one. Pan and elbow often continued approaching through the impact instead of reversing into the drive.

Begin [four reads into recovery](../../scripts/continual/posture_reserve_prior.py), initially opening the shoulder and elbow by .68 and 1.15 radians relative to the ordinary waiting posture. Bias the pan by .55 or .85 radians. **Supplying the correct sign in advance** won eight of nine at both amplitudes and all three lags, including all six old complete misses. It displaced the prior win on the long forecast. Keep .55 rad and one tick. Require the forecast at the ordinary cue to have height .77–.98 m, absolute lateral position .10–.35 m, vertical speed below −.5 m/s and duration below .49 s. These thresholds followed development inspection. CL914 had already informed the problem and design. CL1790 excluded.

## Matched comparison

The [primary rule](../../scripts/continual/posture_reserve_panel.py) predicts the sign from the public outgoing packet at recovery +4 by Gaussian averaging of CL909 side labels. No native states or awards enter the decision. The first visible inward packet after previous legal receipt can redirect preparation or trigger withdrawal. When the ordinary cue arrives, use the new drive only if the low gate and bias agree. Otherwise cancel the positional offset over time while following the ordinary movement, preserving its optical revision. Compare reversing the prediction, each fixed side, no early elbow movement, keeping the biased preparation but always returning to the original stroke, a centered pan, starting at receipt and waiting until the cue.

Use all 113 follow-ups from the 24 historical CL914 games. Original and changed preparations start at the same measured recovery state. Advance the isolated arm under native guard checks to the ordinary cue and place the reached physical arm into the matched incoming state. Keep the previous outgoing ball, opponent response and assisted optical record fixed. The [audit](../../scripts/continual/posture_reserve_score.py) checks exact public action reconstruction including prefix-only preparation, original joint traces through the cue, contact and awards at nominal and ±1 mm cue height. Stable requires legal on all three with identical commands. The perturbed heights are correlated stresses. This isolates the immediate return. Camera occlusion, a responsive opponent, later play and learning on altered trajectories remain untested. No new games, streaks, qualification or live changes.

## What transferred

All ten selected CL914 cues had failed in ordinary play. The correct early sign won all ten with the same commands at all three heights. The seven rightward strikes and three leftward strikes contacted 1.8–32.5 mm from center at nominal height. Measured elbow clearance above its lower bound at approach rose from 0–.037 to 1.325–1.756 rad. The blade center changed by 287–347 mm between approaches, which were up to 90 ms apart. No preparation guard failures. All 2,094 action and height checks completed.

| Preparation | Touches | Legal | Gained / lost | Stable | Stable saves from untouched | Measured RMS rad/s | Measured rapid turns/s |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 100 | 89 | 0 / 0 | 84 | 0 | 1.166 | 3.56 |
| At incoming cue | 96 | 89 | 0 / 0 | 84 | 0 | 1.188 | 3.64 |
| At prior receipt | 92 | 77 | 0 / 12 | 71 | 0 | 1.409 | 4.50 |
| Early centered | 85 | 72 | 2 / 19 | 65 | 1 | 1.506 | 6.98 |
| Early left | 93 | 83 | 4 / 10 | 74 | 3 | 1.588 | 8.45 |
| Early right | 88 | 78 | 7 / 18 | 72 | 3 | 1.574 | 8.30 |
| Predicted side | 84 | 77 | 5 / 17 | 69 | 2 | 1.562 | 8.64 |
| Reverse prediction | 97 | 84 | 6 / 11 | 77 | 4 | 1.600 | 8.11 |
| No elbow preparation | 79 | 74 | 0 / 15 | 69 | 0 | 1.344 | 6.62 |
| Predicted side, ordinary strike | 80 | 73 | 1 / 17 | 65 | 0 | 1.570 | 8.64 |

The predictor chose 69 of 113 signs correctly, only four of ten targeted cues. All four landed at all three heights. One other cue, start 10 leg 2, gained a nominal return by reverting to ordinary from the other side. Even choosing between the two early biases with hindsight gives only 91 legal. Adding unchanged actions as a third option gives 99. These counts refer to the same historical shots and include no later rewards.

**The recovery cost was concentrated on short intervals.** A [post hoc comparison](errors.json) of the 17 prior wins lost under predicted preparation and 72 retained wins found medians of 16 and 38 reads from prior receipt to incoming cue. Ten reads after the cue, measured five-joint position differed from the ordinary movement by a median 1.44 and .014 rad respectively. Blade center differed by 218 and .59 mm at native approach. A useful next test would enforce enough room to resume the ordinary strike when the incoming packet rules out the front option. The benefit of simply predicting direction more accurately is limited.

Across all five joints from recovery +4 through the shortest shared interval capped at 46 reads after the cue, measured jerk divided by speed rose 895 → 1,004 s⁻², issued 1,043 → 1,608. Rapid counts another reversal within three intervals above .001 adjacent displacement or command magnitudes. Issued rapid turns rose from zero to .042/s. Median, p95 and max thread times to predict and construct the full primary plan from the packet history were .61, 1.42 and 4.90 ms excluding ordinary tracking, initial proposal and native physics.

## Did updating help?

The [secondary readout](readout.json) was specified after inspecting predictions, before seeing modified awards. From the same packet stream append each public incoming cue sign after choosing at recovery. Carried updates changed two choices versus frozen, raising legal returns 77 → 78. Reset to practice each game and initially empty both earned 79. Rolling the practice labels by 19 then updating earned 83. On the first six games the ordinary, frozen, carried and reset arms each scored nine, empty and shifted seven. No evidence of useful carry. The first inward observation identified all ten targeted directions but arrived too late for this preparation. Giving that sign early still scored 79 overall, gaining ten while displacing 20.

## Verification

Use revision `77915331a` plus this addition. Verify from the root. For regeneration retain only the three plan files in a separate checkout. Timings affect hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1940_posture_reserve/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_posture_reserve.py

# Regeneration
for part in teach native prior panel score direction errors chart
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.posture_reserve_$part"
done
```

11 tests passed. Approximately 396 CPU seconds including 134.47 on the first panel whose writer failed to serialize a NumPy boolean and 147.38 on the unchanged rerun with explicit conversion. The scorer initially requested an unrecorded side field and the first chart and test attempts lacked scores. Rebuilt the side from the recorded packet prefix and repeated verification. Total includes teaching, both practice runs, analysis, checks and approximately six seconds for the first direction, chart and test attempts. Excludes brief inspections. Usage unknown.
