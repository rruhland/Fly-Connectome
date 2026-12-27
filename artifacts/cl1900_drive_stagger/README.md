# CL1900 · A direct save that disappeared 0.1 mm away

**Keep the existing player.** One of the six complete misses common to all [six historical players](../cl1897_rally_sensitivity/README.md) could be returned on the identical incoming shot. The best demonstration succeeded in one of 42 checks. Reusing it on nearby forecasts displaced two wins and gained none outside the original example.

![Forward and vertical velocity after the strike at 21 initial heights under continuous and rounded commands](exit.svg)

## Same incoming shots

Use [CL1837](../cl1837_after_bounce/README.md) native states and acquired commands. Verified observations, commands, placements and events against [CL1790 fixed](../cl1790_fresh_effort/README.md) for the nine shared trajectories. Every intervention preserved the first ten writes after the assisted cue. The isolated simulator reissued the commands and checked the original contact, award and measured path. Zero-based start and one-based follow-up. These are historical diagnostics with the acquired motor, assisted tracking, unchanged rate bounds and no new online updates. Later recovery and rally length are outside these forks.

[Timing plan](PROTOCOL.md) · [Timing grid](grid.json.gz) · [Second plan](TEACHER.md) · [Search](teacher.json.gz) · [Results](results.json)

| Start / follow-up | Original | Timing contacts / legal of 121 | Teacher contacts / legal of 448 |
|---|---|---:|---:|
| 2 / 7 | Miss | 0 / 0 | 305 / 0 |
| 3 / 5 | Miss | 0 / 0 | 0 / 0 |
| 4 / 3 | Miss | 21 / 0 | 323 / 0 |
| 8 / 3 | Touch | 83 / 3 | 396 / 72 |
| 10 / 7 | Miss | 0 / 0 | 0 / 0 |
| 12 / 1 | Touch | 121 / 0 | 405 / 285 |
| 14 / 2 | Miss | 0 / 0 | 4 / 0 |
| 20 / 2 | Fixture | 16 / 0 | 323 / 2 |
| 22 / 1 | Touch | 121 / 0 | 439 / 120 |

Delaying or advancing the transition into the strike independently for shoulder, elbow and flex vs pan and roll produced only three nominal rescues on 8/3. One also used equal timing. All three failed rounding. The second diagnostic used simulation outcomes to vary position and speed separately on each joint, eight generations of 56 candidates. Even the 26 top legal examples checked across four shots all failed at −1 mm. Zero changes also failed there. This bounded search cannot establish impossibility.

## What happened on 20/2

[Transfer plan](TRANSFER.md) · [Public retrieval](../../scripts/continual/drive_stagger_memory.py) · [Forks](transfer.json.gz) · [Scores and movement](transfer.json)

The original ball hit the camera foot. The best nominal correction requested an additional −.471 rad of wrist flex displacement in the smooth adjustment. With the initial ball height changed by −0.1, 0 or +0.1 mm, forward exit speed was .97, 3.77 or 3.30 m/s and vertical speed 4.28, 2.87 or −1.07 m/s. The ball met the blade near its edge. No claim about physical tolerances. Tracking and movements were held fixed through the height stress.

Store just the public forecast and adjustment from this teacher example. Reuse on five of 180 historical CL1829 follow-ups within a fixed forecast distance. Continuous nominal total 156 → 155 including the demonstrated shot. There was no new win on 8/3, 11/20 or any other shot. Both 11/11 and 19/6 lost their awards in both resolutions, dropping from 36 and 32 of 42 checks to zero. Omitting the speed change or reversing the whole correction gave 154 each. No independent gain. Changing the steering earlier or later alone was insufficient here. Seek a different surface orientation or contact location away from the edge, then check the immediate shot and subsequent play separately.

Across the same measured windows on the five offers, continuous RMS joint speed rose from 1.134 to 1.334 rad/s. Measured jerk per speed fell from 559 to 493 per second squared but absolute jerk rose from 634 to 657 rad/s³. Issued normalized jerk fell from 519 to 459. No rapid turns in either measured or issued rates for these two arms. The rule fails the retention and robustness criteria. No hardware, standard player, sealed inputs or safety controls changed.

## Reproduction

At 44564c69d plus [these files](files.sha256), verify from the repository root. For regeneration use a separate checkout retaining the three plans and removing only generated CL1900 outputs. CPU timing changes hashes. About 204.47 CPU seconds including scoring, chart and seven tests, excluding brief inspections and checksums.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1900_drive_stagger/files.sha256
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_drive_stagger.py
# Regeneration only
for part in native teacher score transfer review chart
do
  taskset -c 2 .venv/bin/python -m "scripts.continual.drive_stagger_$part"
done
```
