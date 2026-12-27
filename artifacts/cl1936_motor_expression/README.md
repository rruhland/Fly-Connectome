# CL1936 · Learned compensation across tasks on unfamiliar arms

**A table movement helped the learner track a bounce request on the newly delayed arm.** Error averaged 1.938 counts vs 2.625 with reset and 2.649 keeping separate memories for the two tasks. Four additional two-count successes with none lost across those eight comparisons. Going the other direction, 1.833 vs 1.860 reset, one gained and one lost. Omitting one arm pair could reverse that smaller advantage. Keep this as evidence for sharing joint response across movements. The general improvement and smoothness requirements failed.

[Protocol](PROTOCOL.md) · [roster correction](INACTIVE.md) · [shared motor](../../scripts/continual/motor_expression.py) · [scores](summary.json) · [commands and receipts](trials.json.gz) · [audit](audit.json)

## What changed

[CL1928](../cl1928_split_load/README.md) learned a common distribution over arm responses with separate hypotheses about offsets at each joint. Here the motor learns how much to adjust a requested joint change using the difference between requested and issued position, estimated load, current and previous rate and changes in those rates. Six coefficients are shared across joints, time and both tasks. The speed terms fade with small position error and estimated disturbance. No future requests, setup labels or physical model in the actor. As before, only the isolated control receives a task label. The same clipping, braking, energy and stop limits apply to every player. No player or hardware changes.

[Gradient-free practice](practice.json) used six prior arm pairs and 108 CL1928 movements across stable, reversed and absent loading. During the search we held estimates of loading fixed from raw trajectories, recomputed the plant under each proposal and charged for tracking error, speed, jerk, turns and travel through the hold. Both jerks fell at near-matched speed. On reissue with own feedback the learned readout gave 1.362 vs 1.401 counts with CL1928, issued rapid turns 115 vs 131 and measured 102 vs 112. Raw measured turns were only 96. This difference motivated checking both command and arm movement on different requests.

## Transfer in both directions

Each of eight new pairs ran two separate sessions with opposite task orders. On A the learner sees task one then task two. On B it sees task two then task one. It returns to A for tasks one and two. Each movement starts at rest, receives eight preceding commands and then 16 active requests and a 15-read hold at 30 Hz. B adds two intervals to the independently sampled actuator delays. The same schedule and requests recur across load panels. Environments change without labels. Scores are absolute error in encoder counts per joint over 31 reads against the same simulated arm under the original commands with no extra load. This counterfactual is confined to the grader. Success means at most two counts of error. One count is .0879°.

We transformed 48 [CL1930](../cl1930_sequence_guard/README.md) moving references and all 48 [CL1925](../cl1925_switch_evidence/README.md) mixed simulated bounce films to pitch requests. Bounds changed 29 table and 46 bounce movements. None matched a practice command sequence. There were 48 distinct table and 45 distinct bounce sequences. The two inactive bounce films both fell on the first restored movement (groups 6 and 7, bounce first), with zero requests after required braking. The first evaluation stopped on encountering a missing activation. We kept these films, recorded the [change](INACTIVE.md) and reran the whole comparison. Stable error on 94 moving requests only was 2.108 vs 2.348 reset and 2.214 isolated. **This is tracking of motion excerpts.** There are no new images, collisions, game results or evidence of learning bouncing from table play alone.

| Stable offsets | Shared | Reset | Isolated by task | Latest body only | Freeze after first movement¹ | CL1928 |
|---|---:|---:|---:|---:|---:|---:|
| First on A | 2.608 | 2.608 | 2.608 | 2.608 | 2.608 | 2.856 |
| Other task on A | 1.900 | 2.079 | 2.079 | 1.900 | 1.900 | 2.032 |
| First on B | 2.247 | 2.278 | 2.260 | 2.247 | 2.241 | 2.337 |
| Other task on B | 1.886 | 2.243 | 2.270 | 1.886 | 2.270 | 1.786 |
| Restore A | 2.375 | 2.824 | 2.439 | 2.818 | 2.427 | 2.327 |
| Other task on restored A | 1.817 | 2.207 | 1.800 | 1.819 | 1.799 | 1.888 |

¹ Learn during each movement, then discard its updates except after the first. A different control froze the readout after preparation while updating the underlying model, giving 3.293 overall vs 2.139 shared. Reversing the estimate gave 6.532. Suppressing the estimate reproduced raw exactly.

On A the initial transfer advantage of 8.6% missed the 10% screen, gaining four successes and losing one against reset. Table to bounce was 1.835 vs 2.081, bounce to table 1.965 vs 2.078. On B the pooled gain vs reset was 15.9%, at least .300 count after omitting any one arm pair. First restoration beat latest by at least .350 after any omission, with five additional successes and no losses. Both the rigid order of arm changes and the grouping of inactive films matter when interpreting this small panel.

| Loading | Shared | Reset | Isolated | CL1928 | Gained / lost vs isolated | Gained / lost vs CL1928 |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 2.139 | 2.373 | 2.243 | 2.204 | 10 / 4 | 11 / 9 |
| Reversed each visit | 2.242 | 2.388 | 2.253 | 2.260 | 9 / 5 | 13 / 10 |
| Two reads late with one redrawn axis | 2.748 | 3.068 | 2.881 | 2.806 | 13 / 1 | 7 / 2 |
| Absent | .294 | .417 | .407 | .102 | 0 / 0 | 0 / 0 |

## Jitter and accuracy

Each cell is raw → learned. Measured speed is in degrees per second. Jerk is normalized by speed. Rapid changes use the CL1854 definition. Travel is mean maximum-axis travel in counts during the hold.

| Loading | Issued rapid | Measured rapid | Issued jerk | Measured jerk | Measured speed | Hold travel |
|---|---:|---:|---:|---:|---:|---:|
| Stable | 142 → 150 | 136 → 125 | 671 → 656 | 442.7 → 443.2 | 10.92 → 10.56 | 19.64 → 19.31 |
| Reversed | 142 → 157 | 136 → 115 | 671 → 652 | 444.9 → 443.7 | 10.91 → 10.55 | 19.64 → 19.46 |
| Late | 142 → 141 | 140 → 110 | 671 → 640 | 526.3 → 525.1 | 10.91 → 10.72 | 19.64 → 19.63 |
| Absent | 142 → 131 | 134 → 127 | 671 → 651 | 443.2 → 437.9 | 10.66 → 10.61 | 19.64 → 19.78 |

Issued and measured speeds stayed within 5% of raw per panel. On the late challenge the averages passed all motion checks, though ten individual movements still added measured rapid turns. Stable first-five tracking error was 2.953 vs 3.110 reset, but reversed first-five error was 3.256 vs 3.130 reset. Removing the learned speed terms gave 56 stable successes vs 42 with them but raised measured rapid turns to 138 and jerk to 454.6. Unloaded tracking exceeded the .25-count cost limit. A general movement improvement is unproven.

## Predicting the real response

[Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv), via CL1867, unchanged recorded commands. Predict each next increment before observing it. Compare evaluating the current body's regression on differences of successive inputs with the original next-position forecast minus current encoder. Learn residuals at each of the first eight read indices by recursive least squares from earlier movements with the same ordinal, using a constant, that predicted change and eight issued changes. Only the main body estimator affects control. The residual forecast is a diagnostic.

| One-read forecast on 51–58 after 41–50 | First five MAE | Third shoulder signs |
|---|---:|---:|
| CL1928 level | 1.223 | 2 / 8 |
| Current weights on input differences | 1.064 | 2 / 8 |
| Add learned residual | .760 | 7 / 8 |
| CL1867 | .838 | 6 / 8 |
| Freeze carried states after 50 | .848 | 4 / 8 |
| Keep residual but reset arm each movement | .724 | 7 / 8 |
| Learn increments from commands directly | .767 | 7 / 8 |
| Read index only | 1.052 | 8 / 8 |

The last four are [post hoc controls](desk_controls.json). The observed third shoulder increment was always positive. A read-index average alone got every sign. The improvement over CL1867 survived any one omission but the arm's presence gave little extra value here. First use on 41 was 2.410 vs 2.416 CL1867, on 51 it was 1.128 vs 1.071. All reads on 51–58 gave .986 vs .963. On stable simulated movements the first-five correction worsened .828 to .849 on the shared learner's own commands. Check whether an informative preparation improves first-use tracking without relying on repeated motion at the same read.

## Reproduction

Run at the repository root. Without output flags these commands verify saved results. 38 targeted tests passed. Total 142.55 CPU seconds including the interrupted 58.02-second evaluation, 5.16 practice, 62.53 complete evaluation, 3.87 audit, 2.22 recorded controls and 10.75 final tests, excluding exploratory checks. The interrupted source listing is a historical record. Fit and evaluation manifests reference the active files.

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1936_motor_expression/files.sha256
for part in fit trial audit desk
do
  taskset -c 1 .venv/bin/python -B -m "scripts.continual.motor_expression_$part"
done
taskset -c 1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_motor_expression.py tests/test_split_load.py tests/test_body_surprise.py
```
