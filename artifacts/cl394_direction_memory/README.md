# CL394 · Learning during an ordinary swing

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/direction_memory.py) · [Results](results.json.gz)

Each column covers the same 40 historical CL324 cues in three groups of 15, 13 and 12. Legal / also legal at both ±1 mm perturbations. Six ordinary commands and rounded joint angles are common to every role. The estimate uses public starting reference and an ordinary body model fitted to 103 separate launches. A key stores the mean issued movement. Its value estimates the unexplained movement from differences in one-step predictions. A ridge regression on key/value pairs compensates the rest of the movement.

| Information | Ordinary | Positive rotation | Negative rotation |
|---|---:|---:|---:|
| None | 29/28 | 4/1 | 10/9 |
| This movement | 29/27 | 9/7 | 16/11 |
| Earlier and current | 28/25 | 13/8 | 15/11 |
| Earlier alone | 28/27 | 12/9 | 12/11 |
| Omit last prior | 28/26 | 11/8 | 14/11 |
| Simple lag model with memory | 26/24 | 6/6 | 20/16 |
| Supplied mapping after six | 29/28 | 23/21 | 29/27 |

**Immediate learning passed. Carry failed.** Current evidence saved 11 changed shots and displaced zero in all three conditions. It reduced RMS error in the mean applied correction from .1117 to .0943 and .1122 to .0933. Carry fell behind current-only on the negative rotation and displaced one ordinary win. The supplied mapping shows substantial remaining headroom. No tuning of the estimator. These are single-offer interventions with a previously learned target, not streaks.

Run `python -m scripts.continual.native_batch direction_memory_trials 0 1 2`, then `python -m scripts.continual.direction_memory_score`. All issued sequences and the factual prefix of each native branch were checked. 2,431 branches, 80.73 CPU seconds, 41.07 s elapsed. Median 1.59 ms, p99 5.15 ms and maximum 8.38 ms for inference and constructing the remaining command sequence offline.
