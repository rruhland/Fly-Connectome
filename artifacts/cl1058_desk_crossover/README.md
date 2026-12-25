# CL1058 · One bounce stroke on the matching arm predicted table motion better than a table stroke on the other arm

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/desk_crossover.cjs) · [Scoring](../../scripts/continual/desk_crossover.py) · [Results and pins](results.json) · [Tests](../../tests/test_desk_crossover.py)

**The acquired prior passed the early prediction screen. Continuing updates lost to freezing that prior on all 11 held table launches.** For the first six exchanges, a single bounce movement on the matching actuator order reduced mean absolute displacement error from .03991° to .02304° against a table movement on the opposite order. Every launch improved after averaging over the two orders and eight individual source fits. Removing the strongest launch still saved .01544°. This tests prediction under fixed commands. There was no ball, active policy change or native table retention test.

## Error in degrees per 30 Hz exchange

| Prior and update rule | First | First six | First reversal | First six holds |
|---|---:|---:|---:|---:|
| Bounce, matching order | .00636 | .02304 | .03414 | .02790 |
| Bounce, opposite order | .00636 | .04417 | .04830 | .05468 |
| Table, matching order | .01012 | .02663 | .03061 | .03546 |
| Table, opposite order | .01012 | .03991 | .04130 | .04445 |
| Bounce, matching and frozen | .00636 | .02269 | .03470 | .02825 |
| Bounce, rotated joint assignments | .00644 | .05066 | .04493 | .05275 |
| Reset | .00000 | .04171 | .03438 | .04209 |
| Repeat last displacement | .00000 | .04661 | .04195 | .05171 |
| Predict zero | .00000 | .12296 | .06991 | .08057 |

Both tasks suffered when only the source arm changed. On ordinary and swapped targets respectively, matching bounce scored .02296° and .02312° versus opposite table .03923° and .04059°. The early wrist error was identical across source orders within each skill, .02444° for bounce and .03234° for table. Only shoulder and elbow responses changed. First-read displacement always rounded to zero. At the first reversal on each eligible axis, matched bounce beat reset on only five launches and lost on six. There were 30 eligible axes out of 33. On the first six terminal holds, matched bounce beat reset on nine launches and lost on two.

**Equal durations allowed different amounts of movement.** A post hoc check found RMS shoulder, elbow and wrist reference changes of .482°, .464° and .454° for the bounce sources, versus .180°, .172° and .266° for the table sources. Stronger excitation could explain why bounce also beat table at the same actuator order. Switching order within the same command history isolates the body effect. The comparison between source skills includes the movement differences.

## Scope and checks

Use first occurrences of 19 unique launch IDs from [CL758](../cl758_table_tool/README.md), eight donors and 11 held targets. CL758 adapted earlier table actions to the desk range and clock. Use the first two moving nearest offers per [CL1052](../cl1052_blade_sessions/README.md) session as bounce donors. Seven of the 40 offers were silent. Center each movement on its starting reference and replay the first 16 exchanges beginning with pitch motion, then hold eight exchanges. Existing desk limits required no further clipping. Reproduce all 32 archived CL758 encoder histories at their original orders.

Each [CL770](../cl770_response_population/README.md) fit received one donor, using only issued references and encoder readings. Clear recent history at the switch, retain the per-axis fit and predict each new displacement before updating. All learned arms except frozen updated on the target. Swapping the two simulated response curves while replaying the same donor isolates actuator identity without giving it to the learner. The evaluator supplies matching and mismatching histories. Autonomous recognition of the change remains untested.

Six tests passed. An independent NumPy convolution and batch ridge reconstruction matched forecasts within 1e-12° on the first held target at both orders across every source for matched bounce, frozen bounce and opposite table. Exact regeneration matched the saved report excluding time. The final single-core run used 1.32 CPU seconds including Node, excluding earlier development, tests and repeat verification. The initial archive check distinguished JavaScript signed zeros. Comparing zero readings numerically resolved that failure.

From the repository root, run these commands with one CPU available.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.desk_crossover
.venv/bin/python -m pytest -q tests/test_desk_crossover.py
```
