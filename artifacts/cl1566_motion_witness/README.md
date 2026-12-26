# CL1566 · Credit for the next ball

**The full-game advantage was entirely downstream of the first changed stroke.** In two historical panels the first differing command changed zero of 19 immediate awards. The very next shots split four times. None of those next shots used the gain, because both players already had long enough camera histories.

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/motion_witness.py) · [Trials](../../scripts/continual/motion_witness_native.py) · [Scoring](../../scripts/continual/motion_witness_score.py) · [Matched data](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_motion_witness.py)

## Test two separate decisions

[CL1562](../cl1562_optical_channels/README.md) isolated the effect of the camera update on movement lookup and on timing. Test these separately with the [CL908](../cl908_intercept_memory/README.md) motor. A second predictor uses how far the observed ball moved in four reads to estimate the initial forecast error. The velocity at the first read and a short drag and gravity correction convert the displacement into a velocity residual. The predictor does not get the velocity at the fourth follow-up. The two estimates can share other camera errors.

Use 281 public labels from CL486, CL488 and CL523 for the prior, including all faults. Continue the same linear fit separately on the CL909 and CL914 carry histories. All 320 earlier approaches there had readable targets. For the 30 short histories that can change actions, choose between rolling and unit gain separately for lookup and time. The lookup receives six forecast coordinates and returns joint travel, rates and a learned time offset. The clock sets the explicit duration before adding that offset. No search or projected movement enters the decision. The original motor training, cue and decoder retain task-specific assistance. Evaluation launch IDs were disjoint from practice, the motor donors and one another.

| Historical short histories | CL909, 18 | CL914, 12 |
|---|---:|---:|
| No revision, nominal / stable | 3 / 3 | 6 / 6 |
| Every rolling / unit combination, nominal / stable | 14 / 13 | 9 / 9 |
| First five eligible, every combination | 4 | 3 |
| Chose different gains for the two inputs | 11 | 5 |
| Changed command vs historical rolling | 15 | 9 |
| Changed command vs freezing the new predictor | 3 | 1 |

The first eligible shot stayed legal on CL909 and failed on CL914 under every combination. Even a hindsight choice among all four crosses cannot add one direct win. Every result matched across all four at each of the three heights. Tying or swapping the evidence, learning cold and freezing the new estimator all tied. The test offers zero informative comparisons for classifying harm between these gains. The five-joint matched sums for rolling → updating were 88.59 → 88.91 absolute rate changes and 10.55 → 10.61 radians of absolute encoder increment changes, with total travel 74.85 → 74.99 radians. Reject promotion. All 450 native branches passed independent tape replay.

## Check complete histories separately

A [post hoc audit](FOLLOWUP.md) of the [paired histories](followup.json) compared CL909 carry to unit (159 vs 144) and CL914 carry to its actual frozen CL909 gain (113 vs 105). [Code](../../scripts/continual/motion_witness_followup.py) checks every earlier observation through each first differing command. It compares the reissued movements including both CL909 arms to the recorded commands and encoders. The fixed arm of CL914 used .94832 and was examined from its original archived game.

Of 48 paired starts, 19 had different commands, always at read four of the first changed movement. Three of those shots failed together. The other 16 succeeded together. Every following pair had at least seven inward packets per arm, excluding a direct gain update from both movements. Median next horizontal bounce distance was 155 mm. The first changed award was already one shot later in these four pairs.

| Launch | Carry / comparison total | Next bounce separation | Next award |
|---|---:|---:|---|
| CL909 7270 | 18 / 11 | 79 mm | Carry only |
| CL909 5697 | 10 / 3 | 83 mm | Carry only |
| CL909 4905 | 4 / 5 | 147 mm | Unit only |
| CL914 10309 | 14 / 3 | 182 mm | Carry only |

These are selected comparisons of the next opportunity. The rest of the streak differences include later decisions and opponent responses. Neither panel establishes sustained benefit from the optical update across different conditions.

## Exchange the ball and the recovered arm

The [selected diagnostic](EXCHANGE.md) used [four alternative starts](../../scripts/continual/motion_witness_exchange.py) and [crossed each ball with both bodies and both forecasts](../../scripts/continual/motion_witness_exchange_native.py). In [32 native trials](exchange.json), changing the recovered body never changed the legal bit at fixed ball and cue. Joint positions at the cue differed by less than 0.00000007 radians in norm. No losing flight was rescued by the other movement. On 7270 both movements returned the successful flight. On 4905, 5697 and 10309 only the matching forecast returned it. Simulator truth served only to transplant the incoming flight. This selected comparison supports credit for the next incoming flight and its observed cue, with no evidence for a recovery-state effect here.

## Reproduction

Use a disposable checkout with the generated CL1566 files absent. Keep CL1562 and all historical files intact. The direct experiment used 31.60 CPU seconds after imports and 39.38 including imports. Scoring used .58 and the paired archive audit 1.63. The selected four alternative histories took 63.34 CPU seconds for native capture after imports and 76.66 including imports. The exchange reissue used 29.89 including imports.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 2 .venv/bin/python -m scripts.continual.motion_witness_native
taskset -c 2 .venv/bin/python -m scripts.continual.motion_witness_score
taskset -c 2 .venv/bin/python -m scripts.continual.motion_witness_followup
taskset -c 2 .venv/bin/python -m scripts.continual.motion_witness_exchange
taskset -c 2 .venv/bin/python -m scripts.continual.motion_witness_exchange_native
taskset -c 2 .venv/bin/python -m pytest -q tests/test_motion_witness.py
```
