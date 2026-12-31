# CL1950 · Replay the measured arm before learning a stroke

**Use measured motion to test the simulator. Keep uncertain contact explanations separate.** On [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) the median first measured rise past 5 mm came after 100 ms. Reaching each target by the next read would give 33 ms. The recorded pitch motion is enough to reproduce the archive’s estimated lift, but even the best shared choice in our initial grid matched both timing and image trajectories on only five of eight activations. The required six were not reached. No new physical trial or evidence of a powered bounce.

[![Measured and requested lifts, relative vertical gap and all eight lateral image comparisons](mirror.png)](mirror.png)

## The arm keeps moving through some holds

All 413 consecutive completed active readings from 18 activations, including the interrupted 45, 55 and 58. Use the three pitch encoders at actual read times on the simulator’s synthetic Ready. Keep pan and roll fixed. The nonlinear simulation lift differs from the published five-axis lift by **0.378 mm** mean absolute error over readings, worst 1.60 mm. Reaching the previous target each read gives 6.229 mm error, staying still 13.116. These are two kinematic estimates. Desk omits absolute pose, grip and independent blade pixels.

- Median measured lift after the first three intervals was 0, 0.97 and 6.26 mm. The corresponding idealized targets give 12.78, 17.81 and 22.58 mm. A pitch target uses a separate initial reference. The idealized control assumes it coincides with the initial reading.
- On 150 intervals after the same pitch target appeared twice, the encoders changed 117 times and modeled travel exceeded 1 mm on 61. Of 101 retained-profile reads with no write, 85 had subsequent motion and 47 exceeded 1 mm. Even among 52 intervals beginning at least 100 ms into an unchanged request, seven exceeded 1 mm. Count only intervals with a completed next read.
- Around the second observed low on 51, rigid blade vertical velocity ranges from −24 to +121 mm/s under the exposure sweep. On 52 it stays negative, −39 to −13. On interrupted 55 it stays positive, +89 to +202. No common label for an active second lift follows. The speed is a local centered difference over 3.33 ms on a piecewise interpolation. It can change abruptly at read boundaries. See [all windows](summary.json).

## Can the simulated ball follow the optical gap?

[Registered comparison](PROTOCOL.md) · [Full grid](grid.json.gz) · [Scorer](../../scripts/continual/measured_mirror_score.py). Use the first descending mark at or below 5.5 held radii and the two preceding marks. Invert the simulated side lens with zero depth displacement, a held radius at 20 cm height and a stationary reference face for this short fit. Fit gravity-constrained incoming motion. Start at the first encoder read. Let the simulated ball evolve without feeding it later observations. Project the ball and moving face separately. Score both strict visible minima below 3.8 radii within 40 ms each. For joint agreement also require coverage of all observed marks between them and mean absolute error at most one held radius on each image axis. The lows are optical cues, not verified impacts.

| Motion at default settings | First / second window | Both | Both and vertical fit | Joint agreement | Image marks covered |
|---|---:|---:|---:|---:|---:|
| Measured pitches | 8 / 6 | 6 | 5 | 2 | 60/61 |
| Stationary | 8 / 5 | 5 | 4 | 1 | 61/61 |
| Target by next read | 8 / 1 | 1 | 1 | 0 | 59/61 |
| Measured with 8 ms later movement inside each interval | 8 / 7 | 7 | 6 | 2 | 61/61 |

Default level rigid blade, restitution .54, 40 ms from exposure center to host, nominal relative scale. At the second visible low the default simulation exited before the mark on 58 and was short to the right in all seven available comparisons, median 3.25 radii. Across 162 alternatives for the measured arm, 1,041 of 1,132 supported second-low projections fell short. Of 1,296 conditional replays, 24 began at or below the modeled plane and were rejected. A single common variant scored at most 5/8. Allowing a different variant per attempt in hindsight covers 7/8, never 58. There are only eight observed trajectories. One missing face in the scored window on 53 is excluded.

Selecting tilt and restitution from earlier completed trajectories gave **3/7** joint agreements on 52–58 vs 1/7 with default, gaining 54 and 57. Freezing after 51 or using only the latest trajectory also gave 3/7. No incremental advantage. All accumulated choices were +4° with restitution .54.

## A confound in the first lesson

[Follow-up plan](DIRECTION.md) · [Sliding comparison](slide.json.gz) · [Code](../../scripts/continual/measured_mirror_slide.py). On 60 shared image marks, horizontal error fell from 2.004 radii to .661 with +4° initial tilt. A level blade with CL1293 sliding friction .19 and −25 rad/s spin gave .690. Across all 61 marks these two predictions differed on average by .253 radii horizontally and .096 vertically. At level with sliding friction, −25, zero and +25 rad/s gave 5, 2 and 0 joint agreements. First impact timing and normal velocity agreed exactly across spin variants. Neither the spin nor the mount was observed. Keep both explanations in training stresses. Choosing a physical grip correction from these images would be unwarranted.

**Timing limit.** The last mark in the incoming fit was consumed after the first simulated crossing on seven recordings, and only 3.82 ms before it on 56. Seven fits include enlarged marks above 1.45. All fits are retrospective. Preserve actual arrival and processing times, separate blade and ball centers, unchanged targets and subsequent motion in future observations. Do not use this replay as an online trigger.

## Offline interface and verification

[Module](../../scripts/continual/measured_mirror.py) · [Tests](../../tests/test_measured_mirror.py) · [Checksums](files.sha256). Use a completed uninterrupted series beginning at zero, pitch columns shoulder, elbow, wrist flex. Each interpolated sample needs its right-hand read. A causal display would lag by up to one interval. No output goes to a controller. The illustrative incoming state below is hypothetical.

```python
from scripts.continual.measured_mirror import MeasuredMotion, blade_path, flight

record = MeasuredMotion(seconds_from_first_read, pitch_change_degrees)
blade = blade_path(record)
result = flight(blade, [0, 0, .20], [0, 0, 0], elasticity=.54)
```

Independent CL701 JS integration reproduced all 413 six-component poses and all 15 first or second simulated contacts on default measured motion including outgoing velocity. The first test passed a null endpoint to the JS reference. Supplying the actual interval endpoint fixed the harness. All 23 tests passed twice, and full replay reproduced the stored output. The initial grid remained byte-identical after adding optional spin. Timed commands used about 71.15 CPU seconds, including generation, duplicate grid, plotting, tests and final verification, excluding exploratory checks. Python 3.12.14, NumPy 2.5.4, Node 24.19.0. At repository root with the pinned Git objects available, the default commands read and compare without saving files.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
sha256sum -c artifacts/cl1950_measured_mirror/files.sha256
for module in score slide plot
do
  taskset -c 1 .venv/bin/python -m "scripts.continual.measured_mirror_$module"
done
taskset -c 1 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_measured_mirror.py
```
