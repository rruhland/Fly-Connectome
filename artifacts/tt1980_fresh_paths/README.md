# TT1980–84 · Which missed returns had another stroke?

The ordinary arm took 32 follow-up shots on the 12 [TT1952 starts](../tt1950_stroke_windows/README.md). It made 20. Six of its 12 misses had a solution in the existing 13 strokes. The online rule picked two of those six and displaced one win when fed those exact arrivals. This separates a movement shortage from a choice problem. Both matter.

## Replay of the physical approaches

TT1980 reissued the actual arm and opponent histories to onset and six controls later. All 105 arrivals matched. From each onset it tested the recorded action and the 13 earlier joint trajectories in the native evaluator. Column zero is the action as played. On a changed trajectory this may be a learned stroke. The ordinary controller was not rerun in its place.

| Source of arrival | Made | Extra if the right earlier stroke was known | Without a winning stroke | Original faults |
|---|---:|---:|---:|---|
| [Ordinary](prior/options.json) | 20/32 | 6 | 6 | 8 rim, 3 short, 1 wide |
| [Online](online/options.json) | 22/34 | 5 | 7 | 3 rim, 2 short, 1 wide, 4 missed contacts, 2 other |
| [Frozen selector](frozen/options.json) | 27/39 | 4 | 8 | 3 rim, 3 short, 1 wide, 4 missed contacts, 1 other |

The 9601 third reply in the online run failed with stroke 13. Strokes 10–12 succeeded in isolation. Freezing the selector avoided the switch, and the actual game continued through the eighth reply. On 15404 neither of the two competing choices worked and all 13 failed. These are different problems even though both games ended.

[TT1981](../tt1981_option_limits/summary.json) measured 36 later edits on all 19 eligible ordinary arrivals with refreshed joint feedback and recorded optics. The best in hindsight recovered six of twelve faults. Five overlapped the whole-stroke set. Only edit 13 on 6240 leg 5 extended coverage. Movement 27 alone traded two wins for two losses and added no coverage beyond the whole strokes. The five still uncovered were 12690, 9572, 15421, 15404 and 10591. The last four were estimated rim contacts. Eligibility matters here. The first three of those five received no late edits.

## Can a different swing cover the gap?

[TT1982](../tt1982_arc_library/protocol.json) tested 64 new geometric wrist arcs on 220 arrivals. It selected six on the first 133 by how many new gaps each covered. The 87 later cases were previously inspected, with disjoint training launches and releases. They consist of 55 TT1703 and TT1745 arrivals followed by the 32 ordinary TT1952 arrivals. The selector observed only its chosen outcomes and carried memory through all 87. Here the ordinary game paths stay fixed even after a different choice. [TT1983 results](../tt1983_arc_transfer/summary.json)

| Options added to the 13 strokes | Additional gaps covered out of 20 | Online | Frozen selector | Cold selector |
|---|---:|---:|---:|---:|
| None | 0 | 56 | 56 | 40 |
| First six arcs | 0 | 55 | 55 | 41 |
| Six learned arcs | 2 | 56 | 57 | 40 |
| All 64, hindsight only | 6 | — | — | — |

Ordinary play made 51/87. The six selected arcs added no coverage on the final 32. The old selector's two online gains on 9761 and 7346 were offset by two later losses on 10189 and 9601. The 10189 displacement appeared with memory from the earlier 55. Starting online memory at the TT1952 boundary displaced only 9601.

[TT1984](../tt1984_motion_metric/summary.json) replaced raw optical features by projected position, time and velocity. It then learned which approach differences predict changes in the set of successful strokes, using earlier practice only. Projection scored 53, the learned distance 53, and permuted metric labels 54. Neither change improved raw onset decisions or prevented the 9601 loss. Keep the original baselines. None of these isolated trials establishes a rally score.

## Reproduce

Run the tests on the retained artifacts. For full recreation in a clean output directory use the repository root with the earlier checkpoints available. The design steps create new directories. Run TT1980 capture and run for each of prior, online and frozen with a worker index 0–2, TT1981 run 0 and report, TT1982 design and run once per index 0–2, then TT1983 and TT1984. Start TT1980 with design once before capture.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_tt1980_fresh_paths.py
```

[Replay](../../scripts/experimental/tt1980_fresh_paths.py) · [Joint edits](../../scripts/experimental/tt1981_option_limits.py) · [Arc practice](../../scripts/experimental/tt1982_arc_library.py) · [Selection](../../scripts/experimental/tt1983_arc_transfer.py) · [Learned distance](../../scripts/experimental/tt1984_motion_metric.py)
