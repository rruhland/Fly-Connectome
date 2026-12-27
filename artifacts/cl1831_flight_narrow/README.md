# CL1831 · One rejected width usually changes a later lift

Requiring ordinary size on the flight channel preserved all 64 openings in 68 previously examined simulated offers. **Four later powered bounces disappeared** on livelier examples in CL1813. Only one loss involved a later first revision. On 181320, 181324 and 181348 the first changed rebound ratio fell from .819 to .803, .871 to .844 and .856 to .836 at the same revision read. On 181343 the revision arrived one read later.

| Same 68 offered releases | Powers 45 / 50 mm | Rises ≥45 mm | Timing floors 45 / 50 | Through 1 / 2 / 3 | Rapid measured / issued | Measured jerk per speed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary | 102 / 99 | 104 | 94 / 91 | 64 / 29 / 9 | 59 / 70 | 484.2 |
| Narrow | 98 / 95 | 100 | 92 / 88 | 64 / 28 / 6 | 51 / 68 | 484.0 |

Use [CL1813's grades](../cl1813_repeat_land/README.md). Ignore the first physical contact, then count consecutive upward paddle speeds above 50 mm/s and sufficient rise before expiry. Floors sum each drop's minimum over 13 timing offsets across ±10 ms on the issued movement. Simulated histories include earlier bounce practice. There was no new evaluation of the physical player.

[CL1830](../cl1830_packet_access/README.md) found 18 affected starts early. Another three saw rejection later. Reran all 21 from preparation through stop on their own images. Twenty changed at least one issued movement. Others had no relevant rejection and kept the original verified play. Four held controls stayed inactive. The [scorer](../../scripts/continual/flight_narrow_score.py) checks delivered positions, velocity history, changed commands and mechanics. Only the velocity channel changed. See [the single-loss study](../cl1832_return_speed/README.md).

Main recorded work 153.05 CPU seconds. During development a temporary study name collided with two historical files. Both were restored byte for byte from the tracked revision. This study was renamed, regenerated and checked against all 21 earlier trajectory files, each byte-identical. Timing excludes the superseded run and setup checks.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/flight_narrow.py) · [Tests](../../tests/test_flight_narrow.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.flight_narrow 0 21 1
.venv/bin/python -m scripts.continual.flight_narrow_score
.venv/bin/python -m pytest -q tests/test_flight_narrow.py
```
