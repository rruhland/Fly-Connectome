# TT1521 · Replies after a falling endline hit or short net clip

The [optional defense](../../scripts/experimental/tt1520_low_defense.py) recovered both targeted misses in paired native replay. Both shots changed wings. Only the short-ball rescue changed multiple dimensions by the [TT1185 thresholds](../../scripts/experimental/tt1185_switch_audit.py).

| Historical point | Matched physical replies before → after | New far contact y, z (m) | Change at y = −1.10 m | Timed patch clearance |
|---|---:|---:|---|---:|
| [TT1451 prior](../tt1451_sweep_games/README.md) 3201 | 0/1 → 1/1 | 1.517, 0.698 | 49.5 cm sideways | 17.88 mm |
| [TT1391](../tt1391_chop_games/README.md) 2871 | 2/3 → 3/3 | 0.454, 0.925 | 37.3 cm sideways, 1.25 m/s pace, 16.6° angle | 18.60 mm |

The endline bounce sent the ball downward below TT29’s incoming height cutoff. An initial broad search behind the endline failed. The revised forecast keeps isolated MuJoCo samples just beyond the rim and prioritizes lifting the ball over the edge while its departure can still pass ordinary native bounce verification. The short ball had 45 legal forecast bounces and zero timed matches in the last failed search. For both cases, a second TT467 search after rejection samples at 55% of the lateral request, preserving the requested side and the original selection score. This fallback trades lateral accuracy for a playable shot. The TT1391 delivery was the third consecutive multiple change within that point.

Two protected sequences also matched in full. TT1451 launch 5189 retained four earned replies, TT1366 launch 2871 retained three, and every one still changed at least two measured dimensions. The receipt contains these four paired points. The runner also attempts a fifth, older TT478 development point (14802). The CPU budget stopped that trial. [TT1522](../tt1522_standard_defense/README.md) subsequently completed it separately. The original miss remained and the events matched.

Both baseline replays matched archived events and placements. Actions and events through the last legal near return were identical across conditions. Every added reply had physical carriage contact, a referee-credited bounce and a timed TT256 crossing from its actual separation. The moving blades and near CAD checks found no penetrations. After the original tapes ended, zero increments kept the near target fixed for 60 and 56 more controls respectively. No replacement opening, learner update or streak comparison enters this diagnostic. These cases guided development and cannot estimate the 99% population criterion.

[Native receipt](replay.json.gz) · [Paired runner](../../scripts/experimental/tt1521_replies.py) · [Checks](../../tests/test_tt1521_replies.py)

Run from the repository root with one CPU and single-threaded BLAS.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1521_replies
taskset -c 3 .venv/bin/python -m pytest -q tests/test_tt1521_replies.py
```
