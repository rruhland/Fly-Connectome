# CL1944 · Relearning the issued rates reduced rapid turns on the original arm

**The new motor gave no reliable benefit from retaining startup information.** On the original 24 releases it matched 17 openings, reduced measured rapid turns from nine to three and raised the 45 mm timing floor by one. At 50 mm the floor fell from 15 to 12. No promotion.

[Practice](../../scripts/continual/rate_distill_fit.py) · [With memory](adaptive.json.gz) · [Without](constant.json.gz) · [Reissue](../../scripts/continual/rate_distill_score.py)

Fit to the broad movement's issued joint changes on 16 earlier CL1902 training histories under three arms. Learn separate phase weights per joint. Keep within-drop encoder feedback in both practice conditions. Train one policy with access to the previous response from [CL1942](../cl1942_opening_memory/README.md) and another with the memory coefficients fixed to zero. Compare equal exposure, with the same initial fit and random draws. Reissue as in CL1942 plus the 48 [CL1938](../cl1938_steady_sessions/README.md) development drops. Keep rehearsal optics and expiry.

| With settling wave | Broad | Carry | Reset | Separate constant | First | Imitation | Carry floor / high / high floor |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 17 | 17 | 17 | 17 | 17 | 17 | 16 / 15 / 12 |
| Pooled | 12 | 10 | 11 | 11 | 11 | 9 | 10 / 9 / 6 |
| Signed | 11 | 11 | 11 | 11 | 12 | 11 | 9 / 9 / 8 |
| Delayed | 9 | 9 | 10 | 10 | 9 | 8 | 8 / 7 / 6 |
| Earlier | 11 | 11 | 12 | 13 | 13 | 11 | 11 / 10 / 9 |
| Signed → delayed → signed | 10 | 11 | 11 | 11 | 11 | 10 | 8 / 8 / 8 |
| Signed → earlier → signed | 11 | 11 | 11 | 12 | 12 | 11 | 10 / 10 / 9 |
| CL1938 soft | 11 | 12 | 11 | 12 | 12 | 7 | 8 / 4 / 1 |
| CL1938 ordinary | 23 | 23 | 23 | 23 | 23 | 24 | 23 / 22 / 22 |

Each row has 24 offers. CL1938 soft gained three former misses at 45 mm and displaced two. Its gain over broad became a loss of one excluding the best setup. Its advantage over reset vanished after omitting its best setup. The separately learned constant tied the nominal result. On CL1938 ordinary rehearsal still earned 28. All four fitted CL1909 responses with wave gave zero soft openings for carry. Constant tied or beat carry in all four switch tests with and without the wave.

Issued rapid turns on original stayed at eight. Mean measured speed was about 20 vs 21°/s and normalized jerk 424 vs 438. CL1938 ordinary rapid measured turns fell from 14 to five, while normalized jerk was 404 vs 403. On signed, normalized jerk was 456 vs 436. For four six-offer groups use `vs`, `omit_vs` and `lost_vs` in broad, reset, constant order. Legacy `groups` and `omit` use earlier four-offer grouping. `modified` compares with original rehearsal.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/rate_distill.py) · [Tests](../../tests/test_rate_distill.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.rate_distill_fit adaptive
.venv/bin/python -m scripts.continual.rate_distill_fit constant
.venv/bin/python -m scripts.continual.rate_distill_score
.venv/bin/python -m pytest -q tests/test_rate_distill.py
```
