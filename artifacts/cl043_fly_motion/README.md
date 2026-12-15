# CL043 · Fly visual sampling geometry and wrist motion

[Plan](PROTOCOL.md) · [Spot response](../../scripts/continual/fly_motion.py) · [Online readout](../../scripts/continual/fly_score.py) · [Scores](results.json) · [Input coverage](cases.json) · [Source and license](../../scripts/experimental/vendor/flyvis/README.md)

**Keep the numerical controls.** The FlyVis offsets beat all five rotated controls on compact drops by a small margin, 9.40 pixels versus a median 9.49. A constant velocity forecast outperformed all learned representations on the two held table games. No wiring or continual improvement criterion passed.

Use the signed counts and relative offsets in the [FlyVis connectivity specification](https://github.com/TuragaLab/flyvis/blob/0a69fa2fc8e1bfe1d837d722c252ab5f5d6fcbfa/flyvis/connectome/fib25-fib19_v2.2.json) associated with [Lappalainen et al., Nature 2024](https://doi.org/10.1038/s41586-024-07939-3). The graph aggregates anatomical reconstructions and modeling assumptions, including signs. Here 65 cell types are tiled uniformly on 37 sites, with our own normalized dynamics. Each of four detected positions becomes a spot in a grid centered on the latest position. Offset rotations preserve the radii and counts within each edge type while changing their alignment across types. A linear online correction reads the central T4 and T5 responses together with recent displacements. The assay uses neither the paper's trained parameters nor the project's original MaleCNS network. It tests one simplified wiring hypothesis on already detected objects. No neural features controlled any robot.

## Next detection error in pixels

Each trajectory receives equal weight. Train on games 0–5 of TT2256, hold games 6 and 7 frozen for table testing. Start each first drop independently from that table memory. Extended refers to four TT2380 drops and compact to four CL038 carry drops. Optics, releases, trajectory durations and physics differ across the groups. The group contrast cannot isolate the effect of the camera.

| Predictor | Table | Extended carry | Compact carry |
|---|---:|---:|---:|
| Constant velocity | 3.109 | 5.992 | 10.381 |
| Learned from displacements | 3.602 | 4.754 | 9.864 |
| Extra numerical features | 3.613 | 4.502 | 9.792 |
| Published offsets | 3.499 | 4.625 | 9.401 |
| Rotated median | 3.523 | 4.653 | 9.485 |

| Published offsets | Extended first five / all | Compact first five / all | Table after extended / compact |
|---|---:|---:|---:|
| Carry and update | 4.59 / 4.63 | 15.87 / 9.40 | 3.65 / 3.45 |
| Freeze | 4.61 / 5.44 | 15.35 / 10.35 | 3.50 / 3.50 |
| Learn from zero | 7.36 / 4.46 | 20.05 / 10.43 | 4.61 / 5.63 |

Early carry beat cold on average on both groups. Over the full release, carry lost to cold on all four extended drops and won on all four compact drops. Revisit scores reuse frozen table probes. They measure detector prediction only. This does not establish that actions improve, that bounce training transferred a previously unknown skill or that real camera behavior matches simulation.

| Window | Frames | Missing four-frame history | Missing following detection given history | Scored |
|---|---:|---:|---:|---:|
| Table training | 933 | 461 | 33 | 415 |
| Table held | 1078 | 571 | 34 | 465 |
| Extended drops | 1440 | 18 | 1 | 1405 |
| Compact drops | 390 | 22 | 2 | 350 |

Each sequence contributes four fewer possible forecasts than frames. Missing table detections limit the conclusion to stretches when the ball detector is active. Runtime was 2.72 CPU seconds for all six graph responses including feature generation, about 0.96 seconds for readouts and scores in the original run.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# Optional regeneration
# .venv/bin/python -m scripts.continual.fly_motion
.venv/bin/python -m scripts.continual.fly_score
.venv/bin/python -m pytest -q tests/test_fly_motion.py
```
