# Compact wrist visibility on two archived motions

The compact, forward-facing TT20 pose preserved early bounce visibility on the archived AM drop. On table launch 4722 it put the incoming ball center in frame at only **1 of 21** exposures, versus **21 of 21** with the extended TT1057 mount. This pilot varied the image viewpoint during command replay. It measured visibility and detections, with all play outcomes inherited from the archives. [Registered protocol](protocol.json) · [Per-frame results](results.json)

| Interval | Frames | Ball center in frame, extended / compact | Any ball pixels, extended / compact | RGB hits, extended / compact |
|---|---:|---:|---:|---:|
| AM through third flight award | 66 | 66 / 66 | 66 / 66 | 61 / 61 |
| AM first descent | 13 | 13 / 13 | 13 / 13 | 8 / 8 |
| 4722 opening through first scored return | 61 | 61 / 7 | 44 / 7 | 6 / 3 |
| 4722 incoming before arm contact | 21 | 21 / 1 | 20 / 1 | 6 / 0 |
| 4722 outgoing toward the first scored landing | 18 | 18 / 6 | 11 / 6 | 0 / 3 |

The compact view put the ball within one radius of its optical plane or behind it on 19 of the 21 incoming table frames. The ball projected outside the image on one other incoming frame. In the extended view, the incoming projected center fell on wrist or support geometry in three frames. In the outgoing window, the paddle, arm and support also crossed the projected center in the extended view. RGB hits use the same unclipped component of at least 12 pixels in both tasks, validated against the rendered ball mask. The table flight fitter can use smaller blobs and retained observations. [Table readout](../../scripts/experimental/tt1371_wrist_planes.py) · [Bounce detector](../../scripts/experimental/tt1061_wrist_bounce.py)

Both cameras used 384×288 images and 134° vertical field of view. The compact view used the TT20 board pose at (+6, +54, −35) mm with its optical axis about 8° from distal −Z. In that view the original extended camera body and struts were removed from rendering, the original foot remained, and the compact bracket and cable were omitted. The jaw, arm and paddle remained visible. A center occluder is the rendered geometry at the projected ball center when that pixel did not show the ball. Physical bracket self-occlusion remains unmeasured. [TT20 pose](../../scripts/experimental/tt20_fixture.py) · [Extended mount](../../scripts/experimental/tt1055_two_tasks.py)

The table replay reproduced all 376 commands, native events and placements. Its sampled ball centers agree exactly with the archive's public evaluation trace. The first scored return occurred at tick 120. The bounce replay reproduced the 720-command tape, all events and the actuator trace, including 35 archived flights at cutoff. Both extended views matched the first frame rendered by the normal sensor entry point byte for byte. These are single selected simulation trajectories. The next visibility comparison can vary the aiming angle or receiving posture on disjoint table arrivals while keeping the aperture close to the housing and modeling the measured bracket and cable. [Table source](../tt2256_wrist_cross/game-2.json.gz) · [AM source](../tt2380_wrist_timing/AM-table.json.gz)

From the repository root, with logical CPU 1 available and MuJoCo EGL configured

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.continual.compact_view --core 1
taskset -c 1 .venv/bin/python -m pytest -q tests/test_compact_view.py
```
