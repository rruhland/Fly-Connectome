# CL1689 · Preserve the first movement and teach recovery

**Neither training distribution added hits over the original feedback.** The model trained on ordinary falls turned one pair into a triple while losing another repeat. Reducing spin and horizontal velocity to one quarter during practice gave exactly the original hit count on every unmodified release.

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/late_credit.py) · [Normal](normal.json) · [Reduced motion](mild.json) · [Screen](screen.json.gz) · [Recount](../cl1692_response_drive/motion.json)

Keep the [CL1688](../cl1688_branch_rates/README.md) evaluation and chronological arm updates. The new direct rate contribution is zero until the public revision exceeds .71 and the original forecast is more than three reads past. Apply seven smooth time features separately to the shoulder, elbow and flex axes. This protects earlier changes within the current movement. Earlier writes can still change on subsequent drops through learning.

Use 25 eligible practice films on each of two response assignments with three ballistic timings. Each of 14 rounds includes the original, best, mean and 96 paired perturbations. Give partial credit for the first missed continuation, price losses relative to the original per offer, and include measured motion. Only the training physics of the mild arm changes.

| Development replay on 48 offers | Hits | At 50 mm | Timing minimum sum | Reached 1 / 2 / 3 | Rapid measured pitch turns |
|---|---:|---:|---:|---:|---:|
| Original CL1680 | 60 | 55 | 52 | 43 / 16 / 1 | 18 |
| Normal | 60 | 55 | 50 | 43 / 15 / 2 | 18 |
| Mild | 60 | 55 | 52 | 43 / 16 / 1 | 23 |
| Normal with activation snapshot | 61 | 56 | 50 | 43 / 15 / 3 | 19 |
| Mild with activation snapshot | 61 | 56 | 52 | 43 / 16 / 2 | 21 |

The CL1692 recount aligns measured encoders with preceding writes. It adds one turn on 168403 to the normal and normal snapshot counts. With fixed, reset and swapped response, normal scored 55, 56 and 53, mild scored 56, 57 and 56. No change in early performance establishes a gain for this later correction. Reject. All images and expiry remained fixed and the special training conditions have no physical verification. About 87.41 CPU seconds.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.late_credit normal
.venv/bin/python -m scripts.continual.late_credit mild
.venv/bin/python -m scripts.continual.late_credit_screen
.venv/bin/python -m pytest -q tests/test_branch_rates.py
```

The shared test also reads CL1688 and CL1692.
