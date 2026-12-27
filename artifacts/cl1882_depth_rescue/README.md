# CL1882 · New drops on arms with delay and ringing

**51 powered lifts vs 52 without extra reach and 49 with calibration frozen.** All medians two. Training a small reach did not transfer its earlier gains. The advantage from continuing to calibrate the body disappeared on excluding the best history.

Generate six new A,A,B,A histories of four lively releases and four separate holds with responsive cameras. Change mount, release, ball, spin, delays and damped oscillatory responses. The [actor](../../scripts/continual/depth_rescue.cjs) combines earlier table and bounce practice with [CL1881](../cl1881_depth_practice/README.md). Use the **same automatic preparation** on both sides of each comparison. Online updates response during this drop and fixed holds it at Ready. Both use the learned displacement. Base and mirror use online calibration without displacement and with reversed displacement. No across-drop memory. The [independent grader](../../scripts/continual/depth_rescue_score.py) reissues every movement from preparation. When an entry alert is absent, it verifies both unmodified alternatives on the same film. On alerts each alternative has its own responsive images. All 16 holds stayed inactive.

| Player | Powers | 45 / 50 mm minima | Reached 1 / 2 / 3 / 4 | Active within high flight | A / A / B / A |
|---|---:|---:|---|---:|---|
| Online | 51 | 44 / 44 | 22 / 17 / 9 / 3 | 51 | 16 / 11 / 12 / 12 |
| Fixed | 49 | 43 / 43 | 22 / 17 / 8 / 2 | 50 | 16 / 9 / 12 / 12 |
| Base | 52 | 44 / 44 | 22 / 18 / 9 / 3 | 52 | 16 / 11 / 13 / 12 |
| Mirror | 51 | 43 / 43 | 22 / 17 / 9 / 3 | 51 | 16 / 11 / 12 / 12 |

All four totals are identical at the 50 mm nominal cutoff. None reached five. Of 21 entries, seven changed commands vs base. Only 188207 changed score, losing a second power. The frozen body comparison changed every tape. Online lost a pair on 188213, gained a fourth on 188217 and went from one to three on 188222. Frozen still had two powered strikes in that last uninterrupted flight. Replication across distinct histories and smoothness both matter.

| Player | Rapid measured / issued | Measured speed °/s | Jerk per speed | 500 ms travel ° |
|---|---:|---:|---:|---:|
| Online | 19 / 24 | 18.84 | 529.41 | 1.225 |
| Fixed | 16 / 23 | 18.84 | 526.92 | 1.288 |
| Base | 18 / 26 | 18.84 | 529.05 | 1.186 |
| Mirror | 18 / 25 | 18.83 | 529.93 | 1.211 |

Common duration for motion, 14 complete matched tails after each player's own cutoff. Generation 473.55 and verification 149.79 CPU seconds. [Desk timing check](../cl1883_desk_deadline/README.md) and [short-flight test](../cl1884_short_flight/README.md).

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/depth_rescue.py) · [Tests](../../tests/test_depth_rescue.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.depth_rescue 0
.venv/bin/python -m scripts.continual.depth_rescue 1
.venv/bin/python -m scripts.continual.depth_rescue_score
.venv/bin/python -m pytest -q tests/test_depth_rescue.py
```
