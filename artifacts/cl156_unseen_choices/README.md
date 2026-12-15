# CL156 · Early choice failed to improve both panels

[Protocol](PROTOCOL.md) · [Cuts](../../scripts/continual/unseen_capture.py) · [Native branches](../../scripts/continual/unseen_choices.py) · [Scoring](../../scripts/continual/unseen_choices_score.py) · [Results](results.json)

On 52 earned shots disjoint from all 927 attempts in the 103-input practice set, the online model gained five and displaced one in A. It gained two and displaced two in B. **Stop this selector.** Each cell gives nominal and stable legal returns from fixed optical histories with action-dependent body motion. Both perturbations must keep the same choice legal. The optical rule is CL151 with CL153's public credit requirement. These are known CL152 stock arrivals, without new live game scores.

| Policy | A / 23 | B / 29 |
|---|---:|---:|
| CL151 rule | 11 / 9 | 18 / 13 |
| Nearest | 15 / 12 | 14 / 13 |
| Equally practiced frozen | 16 / 12 | 17 / 14 |
| Online | 15 / 11 | 18 / 15 |
| Only wins | 15 / 11 | 17 / 14 |
| Only failures | 15 / 12 | 18 / 15 |
| Reset per launch | 16 / 12 | 17 / 14 |
| Cold | 13 / 10 | 18 / 13 |
| Hindsight upper limit | 19 / 16 | 25 / 20 |

The first five were 3 and 3 online vs 2 and 4 with CL151. No write affected the immediate next decision across 50 probes. Prior wins fell from 67 to 63 after B, unchanged after A. Forced exploration gave 16 and 18 vs 16 and 17 frozen, 14 and 17 cold. Two displaced CL151 wins were stable contacts that the optical pose motor missed altogether. On input 23 the projected height fell .25 m by the normal trigger. Input 8 remained high. Input 30 reached the paddle but failed. There were 11 further nominal opportunities across the two panels, including the losses. A better prior and a mechanism for interpreting a completed action are separate needs.

Original TT2051 legal counts were 9 and 16. All 52 original command prefixes, encoder states at onset and nominal awards reproduced. Capture used 266.49 worker CPU seconds, paired movements 63.52 and review .48.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Completed native shards are skipped
.venv/bin/python -m scripts.continual.unseen_capture
.venv/bin/python -m scripts.continual.unseen_choices
.venv/bin/python -m scripts.continual.unseen_choices_score
.venv/bin/python -m pytest -q tests/test_unseen_choices.py
```
