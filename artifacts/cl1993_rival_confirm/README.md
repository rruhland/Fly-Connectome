# CL1993 · The median improves again, to five on fresh games

**19 of 24 games went past two returns, compared with 13 of 24** for the previous movement. Each had one immediate failure. This replicated the direction of the development improvement on fresh games with the locked controllers, though the median came down from seven. No game reached 30. Keep this comparison separate from the previously easier opponents.

| Public player with optical memory | Above 2 | ≥10 | Total | p25 | Median | Best | Replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| High | 13 | 3 | 116 | 2 | 3.5 | 19 | 116/116 |
| Settle | 19 | 4 | 139 | 3 | 5 | 15 | 139/139 |

The alternative movement lengthened 15 games and shortened six. At the first changed action there were four saves and two displaced successes on identical arrivals. The full difference was 23 returns, 13 excluding the largest gain. The subsequent rallies may have differed. A serve with no playable feed for settle at index 12 earned zero and preserved the score. No opponent misses. Three fallback placements each. For settle, follow-up lateral positions ranged from −.362 to +.507 m at 2.29–5.42 m/s. 116 arrivals changed multiple properties. The opponent can still produce correlated placements.

Costs matter. Measured rapid turns rose from 3.21 to 4.53/s, absolute jerk from 1115 to 1341 rad/s³ and jerk per speed from 940 to 961 s⁻². Eleven endings followed withdrawal of the earlier reach. The policy p99 including rendering rose from 81 to 128 ms on a shared CPU, exceeding the 60 Hz budget. Each arm retains an extra overhead camera and assisted local ball tracker. The separate native replay checked the starts, events, scores and all 536 extra views. Native scoring alone cannot certify clearance or qualify a hardware policy.

[Allocation](../tt2435_cl1993_roster/allocation.json) · [Controller lock](lock.json) · [Settle evidence](settle.json) · [High evidence](high.json) · [Score comparison](../../scripts/continual/rival_confirm_score.py)

Keep the locked inputs, including the allocation, sources and lock, for replication. Regenerate the allocation only with the original CL1993 history in a clean checkout. These games now belong to development.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_confirm.py) · [Tests](../../tests/test_rival_confirm.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_confirm settle
taskset -c 0 .venv/bin/python -m scripts.continual.rival_confirm settle verify
taskset -c 0 .venv/bin/python -m scripts.continual.rival_confirm high
taskset -c 0 .venv/bin/python -m scripts.continual.rival_confirm high verify
taskset -c 0 .venv/bin/python -m scripts.continual.rival_confirm_score
.venv/bin/python -m pytest -q tests/test_rival_confirm.py
```
