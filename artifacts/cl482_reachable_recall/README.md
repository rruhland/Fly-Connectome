# CL482 · Remembering feasible changes in joint references

[Plan](PROTOCOL.md) · [Replay](../../scripts/continual/reachable_recall.py) · [Checks](../../scripts/continual/reachable_recall_score.py) · [Scores](results.json)

Project the 70 donor movements against the current reference and joint limits before attention. Separately test feedback tracking the cumulative recalled reference. Preserve the inherited movement cue. Each number gives legal / stable legal under ±1 mm perturbations with unchanged commands on [CL467](../cl467_revisable/README.md). These histories overlap.

| Replay | A, 77 | B, 84 | New wins / displaced wins, A | New wins / displaced wins, B |
|---|---:|---:|---:|---:|
| Original | 53 / 49 | 60 / 56 | 0 / 0 | 0 / 0 |
| Projected | 52 / 41 | 61 / 52 | 3 / 4 | 3 / 2 |
| Projected with feedback | 53 / 41 | 61 / 53 | 4 / 4 | 3 / 2 |
| Original with feedback | 24 / 20 | 28 / 23 | 1 / 30 | 2 / 34 |

Projection helped the feedback variant but both projected treatments lost stable returns on ordinary shots. With raw commands, cumulative targets can carry impossible displacements forward after the reference hits a limit. Stop these treatments. This was an action representation experiment with 1,428 native branches. No new online or median result.

Use CL467 settings and run `python -m scripts.continual.native_batch reachable_recall 0 1 2 3` then `python -m scripts.continual.reachable_recall_score`. Primary, 98.43 worker CPU seconds.
