# CL1707 · Bounce practice changed all 228 table movements and none of their awards

**Keep the CL1609 comparison.** With and without bounce practice, the updating player returned exactly the same 182 of 228 balls. Both displaced one three-height win from the 183 earned with the unchanged CL1609 early movement. The combined observer predicted table motion less accurately than the table-only observer. At the return to bouncing, recent table updates also raised error on the next six bounce movements every time.

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/interleaved_pitch.py) · [Native replay](../../scripts/continual/interleaved_pitch_native.py) · [Scoring](../../scripts/continual/interleaved_pitch_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_interleaved_pitch.py) · [Hashes](files.sha256)

## One history, two sources of movement

[CL1702](../cl1702_transfer_impulses/README.md) reissued small table commands on the same simulated body used for bouncing. Here the tasks keep their own simulated bodies, ranges and command timing. Alternate six archived CL1693 erase bounce episodes with 12 CL1609 native table launches. Each block uses the next bounce installation. Keep one 24-coefficient response model and its full covariance through all four blocks. Start at the CL952 table-derived population prior. Clear the recent commands at each movement boundary. Replaying each installation separately from that prior reproduced the recorded starting response estimates for all 24 activations. Pooling their histories is an experimental intervention.

Use one least-squares update per complete read of three pitch axes. The batch solve at each movement boundary is equivalent to those sequential updates. The input contains eight increments in commanded angle per axis. The target is the next increment of the rounded encoder angle. Both use degrees. At 60 Hz on the table, take every second read and the difference of commanded references between those reads, through the last complete interval at the ordinary forecast time. Each observer learns from its own nominal movements. Bounces use recorded 30 Hz commands and measurements through settling. No future outcomes enter learning.

At the first inward packet use [CL1609](../cl1609_split_pace/README.md)'s frozen predictor trained on 159 earlier CL909 approaches. For each pitch axis, read the sum of the first three response coefficients. Increase the early rate by half the shortfall from one, bounded at 50% extra. Keep pan and roll unchanged. Use the four-read ramp until the ordinary cue, then blend into the same absolute strike target. The correction is an assigned motor rule. Its inputs learn online. Commands are bounded by .8. No backpropagation.

## Direct native table movement

All 228 follow-ups from 48 historical launches, in original CL914 then CL1102 order. These are independent native interventions at the first inward packet, with fixed optical evidence and no live rally history. Verify each unmodified early command, nominal encoder trajectory, contact and award. Original and fast are pinned CL1609 controls. Every row contacted 200 balls. Mean error forecasts the same unmodified early movement from each incoming observer and uses encoder counts per 30 Hz interval. Rapid measured turns total successive reversals within three ticks on one joint above .001 rad thresholds. All eight rows had zero rapid commanded turns. Variation sums velocity changes across five joints on the shared nominal interval and averages over approaches.

| Early movement | CL914 / 113 | CL1102 / 115 | Total / 228 | Error | Rapid turns | Velocity variation, rad/s |
|---|---:|---:|---:|---:|---:|---:|
| Original wait | 89 | 91 | 180 | — | 246 | 25.44 |
| CL1609 full | 92 | 91 | 183 | — | 204 | 21.80 |
| CL1609 fast, all axes | 92 | 91 | 183 | — | 223 | 25.38 |
| Both histories | 92 | 90 | 182 | .875 | 193 | 21.94 |
| Table only | 92 | 90 | 182 | .603 | 201 | 21.86 |
| Both, swapped bounce shoulder and elbow | 92 | 90 | 182 | .874 | 192 | 21.93 |
| Bounce only | 92 | 90 | 182 | 4.955 | 198 | 22.76 |
| Unchanged population with correction | 92 | 90 | 182 | 3.484 | 193 | 22.18 |

All five corrected players tied on every nominal award. Combined vs table only changed every command sequence, with mean measured joint distance at the ordinary cue of 8.80 mrad. The first approach after each insertion scored in both. Over the first five approaches in each block both earned 13/20 at 13.15 mrad mean cue separation. Over later approaches both earned 169/208 at 8.39 mrad. The population and swapped controls also reduced measured turns, so the change gives no evidence of useful transfer.

The four nominal disagreements across all eight players received fixed-command challenges at ±1 mm at first inward sight. Relative to the original, all early movements gained 10309 leg 14 and 10835 leg 2 at all three heights. They gained 13998 leg 2 only at nominal height. All five corrected players lost 3118 leg 2 at nominal height and regained it at both shifts. Full and fast won it at all three. No complete miss became legal. The early movement accounts for all gains. No extension passed the protocol. Unchanged nominal outcomes were not tested for stability in this replay.

## Which updates increased error?

[Follow-up plan](HANDOFFS.md) · [Calculation](../../scripts/continual/interleaved_pitch_handoffs.py) · [Errors](handoffs.json) · [Plot source](../../scripts/continual/interleaved_pitch_plot.py)

![Paired movement errors before and after each task change](handoffs.svg)

This diagnostic followed inspection of the primary results. Freeze the combined observer immediately before and after each block of updates and predict the same upcoming movements. Adding bounce episodes increased error on 227 of 228 table probes. Adding table approaches increased error on all 18 subsequent bounce probes. The next installation also changes. These data cannot separate plant changes from task effects.

The table contributed 4,435 paired intervals and 48,991 summed squared degrees of command increments, compared with 1,301 and 341 from bouncing. Two native writes within a table interval can differ in timing from one bounce write. Both differences limit interpretation. Learning a common response in these circumstances costs accuracy, even when the resulting motions score identically.

## Reproduction

One CPU. Native generation including setup took 89.7 CPU seconds for 1,416 evaluations. Scoring took 2.9 seconds and the handoff diagnostic 1.8 seconds. The four producers create new files exclusively. To rerun use an empty output directory retaining both plans. Tests and hashes work on the published archive.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
(ulimit -t 153 && taskset -c 3 .venv/bin/python -m scripts.continual.interleaved_pitch_native)
taskset -c 3 .venv/bin/python -m scripts.continual.interleaved_pitch_score
taskset -c 3 .venv/bin/python -m scripts.continual.interleaved_pitch_handoffs
taskset -c 3 .venv/bin/python -m scripts.continual.interleaved_pitch_plot
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_interleaved_pitch.py
sha256sum -c artifacts/cl1707_interleaved_pitch/files.sha256
```
