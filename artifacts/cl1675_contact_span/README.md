# CL1675 · Training for uncertainty in contact time

**Practice at several timings helped under timing shifts.** It lost some nominal hits. A simple average during training did about as well as explicit downside protection. Test the protected version with actual delayed pictures in [CL1676](../cl1676_buffered_camera/README.md).

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/contact_span.py) · [Screen](../../scripts/continual/contact_span_screen.py) · [Results](screen.json)

Using the same 56 practice clips as [CL1667](../cl1667_motor_recourse/README.md), replay each of 21 early × 101 later joint rate adjustments on both actuator models. Advance only the ball by −20, 0 or +20 ms using [CL1671](../cl1671_drop_timing/README.md). All 237,552 central counts and the resulting relative value tables matched CL1667. Total 712,656 simulated continuations. As before, combine response assignments with 68% mean and 32% lower value, then aggregate over time. Span uses half temporal mean and half minimum. Motion subtracts a cost for measured pitch acceleration and residual travel over up to 15 samples after stop. All reuse CL1667's split between opening and later value.

Test with public camera recordings held fixed. Recompute each learner's incoming response, direct rate commands, joint feedback, ball and impacts. All CL1668 flexible commands match. Each cell gives nominal hits / sum of per-release minimum hits on nine offsets in 5 ms steps from −20 to +20. These are sampled minima. Each of the 96 law cases reuses a launch across arm and law combinations. The other panels each have 24 releases.

| Motor | CL1555 law | CL1652 changes | CL1668 gentle | Gentle +20 ms | Gentle rapid turns |
|---|---:|---:|---:|---:|---:|
| Rate carrier | 83 / 64 | 22 / 20 | 30 / 29 | 30 | 15 |
| Flexible | 86 / 63 | 24 / 18 | 35 / 26 | 27 | 20 |
| Mean | 84 / 66 | 22 / 20 | 34 / 32 | 33 | 16 |
| Span | 83 / 63 | 22 / 20 | 34 / 32 | 33 | 12 |
| Motion | 84 / 65 | 22 / 20 | 34 / 32 | 33 | 15 |
| Span fixed | 76 / 54 | 23 / 19 | 34 / 30 | 31 | 10 |
| Span reset | 79 / 60 | 21 / 19 | 34 / 30 | 33 | 10 |
| Span wrong | 77 / 62 | 22 / 19 | 33 / 32 | 33 | 10 |

On gentle drops, span preserved 22 first lifts throughout the nine offsets vs 19 flexible. At nominal time both reached 23, with two extra hits and three displaced. First attempts tied at five hits over four installations. At nominal on CL1652 span displaced two repeats. On the law cases it gained two and lost five. Wrong interchanges past shoulder and elbow response coefficients and their full covariance at every boundary after the first offer. Rapid turns count repeated direction changes within three reads on measured pitch axes above 3°/s during active motion.

Holding the film fixes later camera evidence and permission. It cannot demonstrate the resulting feedback loop. The grid differs from CL1671's dense sensitivity test. Recorded practice, film reconstruction and screening cost 95.19, 17.76 and 5.83 CPU seconds respectively.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.contact_span
.venv/bin/python -m scripts.continual.gentle_film
.venv/bin/python -m scripts.continual.contact_span_screen
.venv/bin/python -m pytest -q tests/test_contact_span.py
```
