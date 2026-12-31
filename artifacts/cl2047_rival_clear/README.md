# Support a descending rim under tracking delay

The [edge roster](../cl2028_rival_fresh/README.md) player had a sampled intersection with the table in game 23, point one, tenth incoming ball. Earlier optical estimates showed that recovery of the commanded angle can precede recovery of the measured arm. The added support depends on the near-rim estimates from public joints, reference and one-read extrapolation. It caps supplementary lift at 5 mm and limits its rate and acceleration. This is an engineering safeguard.

The changed rates eliminated three negative samples on that movement. Minimum geometric distance rose from −0.35 to +1.21 mm across 193 sampled positions, with 9.31 mrad peak difference in measured angle. Across all 124 settled wide drives, the guard changed five prefixes and changed no grade on any of the three trajectories. None of these five changed prefixes sampled a new intersection at 480 Hz.

| Replayed swings | Attempts | Both nominal | Both at all three heights |
|---|---:|---:|---:|
| CL2028 carry | 26 | 19 | 16 |
| CL2017 earlier | 48 | 43 | 41 |
| CL2017 next | 50 | 41 | 36 |

Check the guarded drive in a complete-game candidate. Later rallies can change. These local tests cover the movements up to the native recovery or earlier end of the 46-read window. The height variants shift the incoming state by ±1 mm with nominal controls. Sampled clearance is specific to the nominal court, with no physical guarantee. No new learning result. Runs used 97.72 scored CPU seconds. Run each roster in a separate process. An initial combined command wrote the carry result, then hit a simulator setup check before playing the next roster.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_clear47.py) · [Tests](../../tests/test_rival_clear47.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clear47_play carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clear47_play earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clear47_play next
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clear47_score
.venv/bin/python -m pytest -q tests/test_rival_clear47.py
```
