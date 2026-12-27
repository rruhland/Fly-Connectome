# CL1699 · Paired spin practice reduced rapid turns and lost repeats

**Reject both trained additions.** The paired learner cut rapid pitch reversals on the 72 recorded offers but gave up four hits. Each new proposal, including shoulder alone, lost a first lift on 169329.

[Protocol](PROTOCOL.md) · [Paired fit](paired.json) · [Original distribution](original.json) · [Practice implementation](../../scripts/continual/paired_spin_drive.py) · [Development replays](screen.json.gz) · [CL1693 film reconstruction](recent.json.gz)

Learn twelve coefficients from CL1680 and CL1684. One set of three offsets to the direct joint rates applies until the first sample after positive vertical velocity. Then use three smooth time features per axis only on a strong rise. Before the normal revision, use CL1688's .68 split on the two-point evidence. Afterwards use .71 on the revised ratio. Practice 12 rounds of 48 antithetic perturbations plus the old, best, mean and shoulder-only choices. Each actor carries its own online estimates across attempts. Score each movement under three timings. The paired model adds ±8 rad/s to the training roster as alternatives to recorded x spin. Both fits have the same number of proposals, with three times as many physical grades in paired practice.

### Test on 24 switch, 24 gentle and 24 recent offers

Keep each recorded camera stream and stop. Recompute arm movement and encoder updates in order. The recent roster used CL1693 erase. Only this panel has original CL1680 actions to reproduce. Score consecutive powers as in [CL1698](../cl1698_spin_options/README.md). Floor sums the minimum across ±10 and 0 ms shifts. Turns on pitch axes include the measurement following the last write when available. Peak travel uses the available recorded hold up to 16 reads.

| Actor | Hits | High | Floor | First offers | Reached 1 / 2 / 3 | Rapid measured / issued | Peak ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1680 | 86 | 82 | 84 | 15 | 66 / 18 / 2 | 36 / 38 | 2.23 |
| Shoulder alone | 83 | 81 | 80 | 15 | 65 / 16 / 2 | 32 / 27 | 2.15 |
| Paired | 82 | 79 | 79 | 14 | 65 / 15 / 2 | 25 / 21 | 2.12 |
| Original distribution | 85 | 83 | 81 | 15 | 65 / 17 / 3 | 30 / 20 | 2.12 |
| Paired fixed | 83 | 78 | 78 | 15 | 64 / 17 / 2 | 17 / 23 | 2.16 |
| Paired reset | 82 | 77 | 80 | 14 | 65 / 15 / 2 | 20 / 21 | 2.15 |
| Paired snapshot | 83 | 80 | 80 | 15 | 65 / 16 / 2 | 25 / 20 | 2.15 |
| Paired swapped | 79 | 76 | 75 | 14 | 63 / 14 / 2 | 23 / 23 | 2.13 |

The paired update gained two and lost six powers. Totals by panel fell from 23 / 35 / 28 to 22 / 34 / 26. Weak total stayed at 30. Roughly 82.88 CPU seconds including the reusable CL1693 reconstruction.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.paired_spin_drive paired
.venv/bin/python -m scripts.continual.paired_spin_drive original
.venv/bin/python -m scripts.continual.paired_spin_drive_film
.venv/bin/python -m scripts.continual.paired_spin_drive_screen
.venv/bin/python -m pytest -q tests/test_spin_options.py
```

Shared tests use the supplied later studies. Timings in regenerated archives affect hashes.
