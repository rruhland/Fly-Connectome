# CL1964 · Earlier vision helped the arm reach high shots but exposed a poor drive

**Keep ordinary play.** From 159 CL909 follow-ups, the extra overhead camera let the new movement rescue four high failures. It displaced 28 wins. Three failed during withdrawal. The other 25 used the new drive. It often sent the ball too low. Stop before a CL914 test of this player.

[Diagnostic plan](PROTOCOL.md) · [Roll comparison](NET.md) · [Direct practice plan](PRACTICE.md) · [Audit](results.json) · [Checksums](files.sha256)

## Timing with advance knowledge

[CL1960](../cl1960_rally_rebuild/README.md) constrained the opportunity for a high return behind the shoulder. The [new teacher](../../scripts/continual/rally_rebuild_front_fit.py) aims forward while the ball is still rising. It pans toward the upcoming shot and rolls the wrist the other way, bringing the opposite face to the ball. It fits five angles, five rates, timing and cross-court departure with a net clearance penalty. These diagnostic comparisons grant the teacher the true nominal path, earlier receipt time and eventual direction. The diagnostic serves only to measure physical opportunity.

Use every high loss with an initial optical cue over 1.20 m in [CL909](trial_909.json.gz) and [CL914](trial_914.json.gz). Preserve the assigned movement and its contact time, start shoulder travel at different times and begin other axes at the first inward reading. The comparison uses four reads of terminal drive and zero lag allowance. The [runner](../../scripts/continual/rally_rebuild_front_trial.py) includes a shorter terminal drive, another lag allowance and earlier onset for other axes. Those did not improve nominal totals over the primary receipt onset. A stable award means a legal reply at nominal incoming height and ±1 mm with identical commands.

| Shoulder onset relative to the previous legal receipt | CL909 touched / legal / stable of 6 | CL914 touched / legal / stable of 8 |
|---|---:|---:|
| 12 reads earlier | 6 / 4 / 4 | 8 / 4 / 1 |
| At receipt | 6 / 4 / 4 | 8 / 4 / 1 |
| 8 reads later | 6 / 4 / 4 | 8 / 3 / 1 |
| 16 reads later | 6 / 3 / 3 | 3 / 1 / 1 |
| First inward reading | 1 / 0 / 0 | 0 / 0 / 0 |

The incoming reading followed receipt by 24–34 reads on CL909 and 24–28 on CL914. Starting eight reads after receipt left 16–20 reads, or 267–333 ms, before that observation on CL914. Median shoulder shortfall at the intended arrival rose from .013 rad with this earlier start to .686 rad when waiting. The comparison indicates a timing cost without establishing an exact deadline.

The two remaining CL909 failures at receipt left the blade with vertical speeds .65 and .46 m/s. Three CL914 failures contacted within 70 mm yet left with negative vertical velocity. The [roll diagnostic](net.json.gz) changed the final wrist angle by ±.05, .10, .15 or .20 rad, retaining the same intended drive. Across all nine positions, the same two CL909 losses remained. No alternative beat four nominal rescues in either group. One CL914 angle gave two stable rescues. This informed no player change.

## Direct public comparison on CL909 practice

The [bank](bank.npz) uses 65 optical forecasts over 1.15 m and mirrored or perturbed examples for 3,412 optical demonstrations. The teacher uses an optically fitted body model and an approximate flight model here, excluding native trajectory information. The [player](../../scripts/continual/rally_rebuild_front.py) uses assisted camera forecasts and the extra [CL1962](../cl1962_rival_rgb) 640 × 480 overhead view of the physical opponent. Images are delayed two reads. At recovery +8, the initial forecast uses up to recovery +6 imagery. Both predictors exclude the current practice game. The motor bank itself includes these CL909 cue examples.

An estimated height over 1.16 m begins a shoulder rise at the previous legal receipt. Estimate speed from the median demonstration travel, .02657 rad per read. Early low packets can interrupt it. A high estimate on the fourth read starting from the first inward packet can start motion on other axes. Revise at the cue and optionally from the later rising optical reading as in CL1960. The ball-only comparison removes the extra camera from the initial prediction. No online updates to either new predictor, teacher fitting during play, backpropagation, simulator inputs or hidden launch identity.

| Practice player | Touched | Legal | Gained / lost | Stable | High / 58 | First six games / 44 | First follow-up / 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 147 | 135 | — | 123 | 52 | 38 | 22 |
| Extra camera | 146 | 111 | 4 / 28 | 102 | 31 | 31 | 16 |
| No post-bounce revision | 146 | 112 | 4 / 27 | 101 | 32 | 31 | 15 |
| Ball only for initial forecast | 146 | 128 | 1 / 8 | 115 | 47 | 36 | 20 |

The extra camera initiated 66 rises, covering 52 of 58 high approaches and all six high losses. With ball only, 20 rises covered 13 high approaches. Of 39 new camera-assisted drives, 37 touched and only 12 earned awards. Median contact radius 60 mm and vertical exit speed .48 m/s. Twelve displaced wins contacted within 65 mm. The earlier drive needs more reliable departure at variable height and speed. Improving the early classification alone would leave most of the cost.

[The practice log](practice.json.gz) contains 501 native height checks on the 71 shots changed by at least one arm. Other approaches use the unchanged CL1935 baseline. All 636 action sequences were reconstructed from public data. [The scorer](../../scripts/continual/rally_rebuild_front_score.py) also reissued the privileged proposals for the separate 1,134 timing and roll checks. Common five-axis motion windows across changed cases run from recovery +4 to at most 46 reads after the cue. Measured RMS speed rose from 1.128 to 1.276 rad/s and rapid turns from 2.83 to 3.50/s, with jerk per speed 831 to 801 s⁻². Issued normalized RMS speed .215 to .244, rapid turns zero to .021/s, jerk per speed 916 to 954. A rapid turn repeats a reversal within three reads with both increments above .001. No guard failures.

The incoming shot, earlier opponent response and camera streams remain historical. Direct comparisons stop at the current reply. No new matches, qualification, physical equipment changes, retention or learning in altered histories. CL914 results concern privileged practice diagnostics only.

## Reproduction

Use table-tennis 777098c8f6d93bbb4b7ed20e516b4257f662f0c7 and CL1960 and CL1962 files including the camera-909 observations. Retain all three plans and regenerate only in a separate copy with generated outputs absent. Timing affects hashes. About 216 CPU seconds including an initial 48 s practice run that failed during JSON encoding of a NumPy boolean. Converted that field to a standard boolean, repeated the same practice, and passed four tests. Excludes brief inspections.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1964_rally_rebuild_front/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_rebuild_front.py

# Regeneration only
taskset -c 2 .venv/bin/python -m scripts.continual.rally_rebuild_front_trial 909
taskset -c 2 .venv/bin/python -m scripts.continual.rally_rebuild_front_trial 914
for part in net bank pilot score
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.rally_rebuild_front_$part"
done
```
