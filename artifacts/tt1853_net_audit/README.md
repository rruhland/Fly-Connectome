# TT1850–53 · Live short net defense

**The physical partner recovered both known misses.** The arm touched both replies and failed to return them legally. Each fault ended a streak that had previously continued on a new opening after the partner missed. Those restarts had each yielded one additional player return.

| Historical launch | Role | TT1366 player returns | TT1850 player returns | Matched result |
|---|---|---:|---:|---|
| 4415 | TT1745 prior | 2 | 1 | Partner recovered a double clip |
| 8721 | TT1543 fixed | 5 | 4 | Partner recovered a single clip |
| 14716 | TT1745 prior | 1 | 1 | Existing net reply preserved |
| 7346 | TT1703 fixed | 8 | 8 | Existing net reply preserved |
| 14193 | TT1745 prior | 5 | 5 | Ordinary exchanges preserved |

The [opt-in partner](../../scripts/experimental/tt1850_net_fallback.py) wraps TT1366. Once per unplanned earned approach after stage one, its isolated forecast checks for net contact and a first post-bounce sample within 20.5 cm of the net. Only then does TT1810 search 7,168 physical proposals and verify at most 80 approaches. Defensive shots retain the target draw and favor lateral accuracy, with no requirement to achieve every requested spin or pace. The original partner, controller, roster files and referee remain unchanged.

The [five full games](../tt1851_net_games/) started from their respective archived learning states. Each ran to arm fault with public player regeneration and separate native replay. The two changed games reproduced their first 17 and 45 events, including the last legal player bounce and table separation. The first changed player commands came after far contact. Both far contact, separation and bounce sequences exactly matched TT1810, so the same timed certificates apply to actual departures. The three control games preserved commands, events, placements, public windows, credit and final memory. [TT1852](../tt1852_net_controls/switch.json) additionally replayed 3,899 commands across the original 12 TT1366 games. All 14 points, including two unplayable feeds, preserved event and placement hashes and all 25 earned replies.

| Five-game measure | TT1366 | TT1850 |
|---|---:|---:|
| Physical replies / player returns | 19/21 | 19/19 |
| Arm returns on earned replies | 14/19 | 14/19 |
| Replies with at least two large changes | 14/19 | 14/19 |
| Unknown consecutive changes | 1 | 2 |
| Median absolute topspin change, rad/s | 17.34 | 19.20 |
| Median absolute sidespin change, rad/s | 7.53 | 7.16 |
| Grid cells offered out of 67 | 14 | 15 |
| Grid cells with a return | 14 | 14 |
| Qualified cells | 0 | 0 |

The first two starts informed TT1810 and the others were selected controls. The changed trajectories displaced later openings and replies, so whole-game totals describe different opportunities. The [audit](summary.json) supports recovery on these examples only. No population reliability estimate or player qualification follows.

To reproduce from the repository root, run each stage in its own process. The live worker installs a native drive that must be released before the independent witness starts. The design command creates a new artifact directory and is only needed in a clean checkout without the saved protocols.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1851_net_games run
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1851_net_games replay
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1852_net_controls
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1853_net_audit
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1853_net_audit.py
```
