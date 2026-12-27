# CL1886 · Separating arm travel from ball travel

**All seven retained real drifts still point right after accounting for the motion inferred from the encoders.** The median was +2.28 held ball radii in the original relative coordinates. At 40 ms assumed frame age, the corrected median was +1.79 radii. Arm movement alone in this model cannot explain the discrepancy with the new short-flight simulation.

Public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) reports horizontal ball position relative to the moving face. For the retained pairs of [CL1883](../cl1883_desk_deadline/README.md) and [CL1884](../cl1884_short_flight/README.md), interpolate the recorded pitch encoders at both visible lows. Use the [CL1881](../cl1881_depth_practice/README.md) nominal linearization, 20 mm per radius, and add the projected blade change to relative displacement. This is a local approximation. Separate centers are available in simulated images, which lets us test the estimate against actual ball image motion.

| Simulated sample | Paired / total | Uncorrected MAE | Corrected MAE | Sign reversed MAE | Improved / worse |
|---|---:|---:|---:|---:|---:|
| Earlier | 108 / 120 | .125 | .070 | .207 | 80 / 28 |
| Fresh lively | 24 / 24 | .126 | .085 | .211 | 17 / 7 |
| Short | 19 / 24 | .174 | .061 | .300 | 16 / 3 |

Use simulated exposure midpoints for this table. At 40 ms assumed age the three corrected errors become .087, .089 and .125. With 10 ms, the short simulation gets worse at .294 and 16 of 19 errors increase. Exact timing matters. The short panel's median second-low exposure age is 62.5 ms, remaining optical time 110 ms and physical time 103 ms. One of 19 pairs lasted eight reads. All pairs match both actual contact times to within 50 ms after accounting for exposure. Missing labels remain unfilled.

For Desk, using ages 10, 40 and 70 ms produced medians +1.83, +1.79 and +1.81. Reversing the axis gave +2.44, +2.47 and +2.49. All seven stayed positive under every treatment. These are sensitivity estimates. Separate face and ball centers, camera calibration, flex and true timing are unavailable. Neither spin nor tool angle can be identified from the residual alone. A better simulated challenge should include persistent setup-dependent lateral drift in addition to short flights. Require both image directions across setups to distinguish useful learning from a constant bias. Analysis 3.18 CPU seconds.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/face_travel.py) · [Tests](../../tests/test_face_travel.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.face_travel
.venv/bin/python -m pytest -q tests/test_face_travel.py
```
