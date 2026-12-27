# CL1891 · What a higher release does to actual observations

**A higher drop helped some openings and cost others.** Three extra powers with 40 mm more height shrink to one after omitting the best four-offer group. Another 40 mm lost the initial fixed-camera view of the ball eight times. Do not change release advice on this evidence.

Use the [CL1884](../cl1884_short_flight/README.md) simulated bodies, between-joint differences, mounts, seeds, launch laws and online player, changing only held height. Start from the original 174–248 mm range. All 24 Ready prefixes matched across heights. Each new run has its own responsive side and wrist observations, gates and encoder updates. The four holds stayed inactive at each height. Each movement was independently reissued and compared with the saved joint trajectory and contact grades. See [grader](../../scripts/continual/release_coverage_score.py).

| Extra height | Held side ball and paddle frames | Starts | Powers 45 / 50 mm | Timing floors | Openings / pairs | Gained / lost powers |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 315 / 342 | 22 | 9 / 5 | 5 / 5 | 8 / 1 | 0 / 0 |
| 40 mm | 315 / 342 | 21 | 12 / 11 | 11 / 10 | 11 / 1 | 3 / 0 |
| 80 mm | 208 / 342 | 14 | 9 / 7 | 8 / 7 | 6 / 3 | 3 / 3 |

All 24 offers count at each height. Median zero, no triples. The first impact is excluded. Powers need >50 mm/s upward blade speed and sufficient rise on every eligible hit. A timing floor sums per-release minima over 13 offsets within ±10 ms with the same commands. At +80 mm three previous openings were lost and the net after omitting the strongest group was −1. On 188402, 03, 10, 11, 12, 18, 19 and 20 the side ball was missing throughout all frames delivered through the release read. None activated. See [wider camera comparison](../cl1894_wider_table/README.md).

Median initial rises 56.2 / 68.2 / 80.6 mm, upward paddle speed 0 / −6.9 / −19.3 mm/s. Retained optical pairs 19 / 17 / 11. Median periods 224 / 266 / 266 ms. Median time remaining at optical confirmation to the next physical encounter 103 / 143 / 138 ms, measured with the [exposure audit](../cl1883_desk_deadline/README.md). The measurement sets differ. Added energy in [CL1890](../cl1890_separate_timing/README.md) left the optical clock unchanged and could not capture this interaction.

On 14 jointly active offers over a common 8.67 seconds, five-axis measured / commanded rapid turns 7 / 6, 11 / 11, 5 / 10, measured speed 19.24 / 20.05 / 20.86 degrees per second and jerk per speed 453 / 446 / 421. Mean complete 500 ms travel .288 / .687 / .686°. The fastest condition was more than 5% faster. No evidence of smoother movement. CPU 375.90 s generation and 157.88 s verification.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/release_coverage.py) · [Tests](../../tests/test_release_coverage.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.release_coverage 40
.venv/bin/python -m scripts.continual.release_coverage 80
.venv/bin/python -m scripts.continual.release_coverage_score
.venv/bin/python -m pytest -q tests/test_release_coverage.py
```
