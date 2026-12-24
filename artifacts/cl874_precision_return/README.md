# CL874 · The simpler update made more returns

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/precision_return.py) · [Replay](../../scripts/continual/precision_return_replay.py) · [Score](../../scripts/continual/precision_return_score.py) · [Results](results.json) · [Checks](../../tests/test_precision_return.py)

**Stop transferring the specific pattern of body variation.** Preserving initial predictions while changing how much the arm learns in different directions helped vs the original update. Spreading the same total confidence evenly over the four body features made five more returns with six fewer opening reversals. Only the amount at each time horizon came from the bouncing experiment in that control. Its strength could be replaceable with a generic value. No setting promoted.

## Eight different openings from the development roster

| Memory | Legal returns | Total | Median | Opening turns | Speed °/s | Jerk / speed s⁻² | Turns / moving s |
|---|---|---:|---:|---:|---:|---:|---:|
| Frozen | 3 3 2 2 3 2 1 4 | 20 | 2.5 | 27 | 120.3 | 918 | 23.61 |
| Original update | 2 3 3 3 2 1 1 4 | 19 | 2.5 | 29 | 119.8 | 871 | 24.44 |
| CL873 precision | 3 3 2 5 2 2 2 5 | 24 | 2.5 | 35 | 120.4 | 897 | 25.58 |
| Uniform precision | 3 6 4 2 7 1 3 3 | 29 | 3 | 29 | 119.7 | 895 | 24.89 |

No immediate failures. Original updating improved starts three and four vs frozen, losing on one, five and six. Precision gained five vs original with one loss, but lost to uniform on starts two, three, five and seven and exceeded the opening motion limit of 31 turns. Uniform gained ten vs original and nine vs frozen. Removing its largest gain left five in each comparison. These uniform comparisons are retrospective. Uniform lost to original on starts four and eight and to frozen on six and eight. Training on the arm's own actions still lacks a demonstrated outcome learning benefit.

The measured motion window is 30 intervals after the first request at 60 Hz. On start seven, frozen and precision entered recovery at interval 29. The earlier scorer assumed no recovery in that window. Include the final interval in the fixed comparison, and also report results over 29 intervals for all starts. Shortening the window gave 25, 29, 33 and 29 turns respectively. The decision is unchanged. The final column covers whole games.

All four policies began with identical coefficients and the same first command. Frozen retained the original table coefficients. For each updating role the count of prior experience was verified at every request. The independent replay initially read the first eight cards. A separate replay entry point now takes the specified second eight from the original allocation. The saved live games were unchanged. Reissued commands, native events, placements, scoring and all 32 terminal arm faults checked. The opponent returned all 92 legal arm shots in this small sample. No new reliability or coverage claim.

Same assistance and training limitations as [CL873](../cl873_equal_action/README.md). The opening cards are disjoint from CL873. These are existing development conditions with the same local continuation numbering. No physical trial or table qualification. Uniform policy p99 1.81 ms, whole loop 27.79 ms under parallel load. Recorded CPU 417.59 s for the live games, successful verification and scoring. Regenerate in a disposable copy with CL873 dependencies.

```sh
python -m scripts.continual.native_batch precision_return 0 1 2 3
python -m scripts.continual.native_batch precision_return_replay 4 5 6 7
python -m scripts.continual.precision_return_score
python -m pytest -q tests/test_precision_return.py
```
