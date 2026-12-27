# CL1918 · One continuous rate law reduced rapid turns but lost earlier pairs

Train the whole movement from activation. Remove the discrete change of controller at the first optical low from [CL1911](../cl1911_third_cycle/README.md). Over 48 CL1916 responsive recordings, reissuing pitch with the new law retained six triples. It cut rapid measured turns from 83 to 40. It also lost four powered lifts, weakened the timing floor and worsened settling. **Keep for further practice only.**

[Fit](fit.json.gz) · [Training](../../scripts/continual/inertial_rate_fit.py) · [Reissue](../../scripts/continual/inertial_rate_score.py)

Fit the actual issued commands of the shared teacher, including clipping, in the 32 CL1902 practice examples. Use 16 smooth time features from the first optical forecast, their interaction with each ongoing body estimate and three feedback terms for prior rate, tracking error and encoder motion. No material input, teacher or search at decision time. Use the same initial forecast, limits, stale guard and stopping. Rank antithetic samples with an elite search, charging for displaced earlier powers, speed, both rapid-turn counts, jerk and residual travel in available pitch readings. Select over five timing offsets on practice. Then check 13 offsets at 45 and 50 mm, and complete tail where available. Regression is the initialization before the physical search.

| Panel and player | 45 / 50 mm | Floors | Open / pair / triple | Rapid measured / issued | Speed °/s | Jerk per speed s⁻² | Tail ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| Practice, CL1911 mixed | 59 / 53 | 54 / 45 | 32 / 17 / 10 | 35 / 51 | 19.11 | 525 | .174 |
| Practice, new | 60 / 52 | 50 / 45 | 32 / 14 / 14 | 20 / 21 | 19.45 | 482 | .270 |
| Later, CL1911 mixed | 30 / 26 | 27 / 22 | 16 / 9 / 5 | 19 / 22 | 19.48 | 507 | .172 |
| Later, new | 29 / 27 | 26 / 24 | 16 / 7 / 6 | 11 / 10 | 19.68 | 465 | .197 |
| CL1916, CL1911 mixed | 78 / 72 | 74 / 66 | 48 / 24 / 6 | 83 / 109 | 20.26 | 534 | .582 |
| CL1916, rehearsal reissued | 75 / 72 | 72 / 64 | 48 / 27 / 0 | 30 / 39 | 19.77 | 469 | .233 |
| CL1916, regression | 75 / 66 | 69 / 56 | 48 / 21 / 6 | 74 / 101 | 18.79 | 548 | .780 |
| CL1916, new | 74 / 68 | 67 / 58 | 48 / 20 / 6 | 40 / 61 | 20.64 | 496 | .760 |
| CL1916, new frozen after Ready | 72 / 66 | 66 / 62 | 48 / 18 / 6 | 48 / 53 | 20.54 | 504 | .749 |

CL1916 speed-dependent powers went 47 → 46. Only two of the six new triples cleared 50 mm across all shifts vs five before. On constant response 31 → 28. The most abrupt motions became less frequent but the learner spent its motion at the expense of second contacts and settling. Five-joint movement uses each mixed recording's own active interval on CL1916. Their full observation lengths differ from the common windows in the [CL1916 comparison](../cl1916_recognize_motion/README.md). Here the same camera frames, pan, roll, and expiry are reused for the alternative actions. 191604 speed had no complete post-expiry interval. Different releases can share setups. No responsive reevaluation of this variant, hardware or new-skill claim.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/inertial_rate.py) · [Tests](../../tests/test_inertial_rate.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.inertial_rate_fit
.venv/bin/python -m scripts.continual.inertial_rate_score
.venv/bin/python -m pytest -q tests/test_inertial_rate.py
```
