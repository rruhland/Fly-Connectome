# CL1926 · Earlier preparation for weak rebounds

**Soft-ball openings rose from one to five out of twelve. The arm spent its remaining travel.** At ordinary response on CL1909 and on both CL1916 responses, the new movement protected all 60 openings but lost all 30 second lifts. The within-drop observer frozen after Ready still got the same five softer openings. This is a practice effect. No evidence that the online updates helped.

[Practice](../../scripts/continual/impact_coverage_fit.py) · [Reissue](../../scripts/continual/impact_coverage_score.py)

Fit on 16 CL1902 constant-response releases, scoring each movement against .54 and .62. Broad uses both scores, narrow only the latter. Both start from CL1908 rehearsal and optimize a direct smooth residual on the public initial forecast, continually observed body response, previous issued rate, measured joint change and prediction residual. The same camera sequence drives each counterfactual movement. The evaluator supplies simulation reward in practice. All records preserve body feedback, the earlier pan and roll, supervision, camera timestamps and expiry. The study is a mechanical screen with previous bouncing practice.

| Reissue | Rehearsal | Narrow | Broad | Broad frozen |
|---|---:|---:|---:|---:|
| 8 later CL1902 drops | 13 | 10 | 8 | 8 |
| 12 softer CL1909 | 1 | 3 | 5 | 5 |
| 12 ordinary CL1909 | 15 | 13 | 12 | 12 |
| 24 CL1916 constant | 35 | 30 | 24 | 24 |
| 24 CL1916 speed-dependent | 40 | 36 | 24 | 24 |

Count consecutive 45 mm powered lifts, beginning at contact two. On the softer panel, the one inactive release stays in the denominator. Three broad openings survived at 50 mm under every timing shift vs zero rehearsal and zero narrow. Four extra openings split 1/0/1/2 by setup. At 22.15 vs 20.91 °/s, broad was 5.9% faster than rehearsal, just outside the 5% comparison. Both had one rapid measured turn and similar tail travel. CL1916 constant had 18 vs 15 rapid measured turns and .241 vs .178° tail travel. On 191604 the new preparation raised blade speed from 244 to 341 mm/s at the first active encounter but the next speed fell from 269 to −74 mm/s. No promotion. A camera-responsive check is needed to distinguish a real advantage in opening from a recording artifact.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/impact_coverage.py) · [Tests](../../tests/test_impact_coverage.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.impact_coverage_fit
.venv/bin/python -m scripts.continual.impact_coverage_score
.venv/bin/python -m pytest -q tests/test_impact_coverage.py
```
