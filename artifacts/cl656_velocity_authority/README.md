# CL656 · Recognizing weak returns was easier than fixing them

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/velocity_authority.py) · [Audit](../../scripts/continual/velocity_authority_score.py) · [Results](results.json) · [Tests](../../tests/test_effect_modes.py)

Independent task_credit review identified a candidate weak return signal in CL642, the sum of forward and upward departing speeds. Exclude all samples of the current launch when fitting the lower tenth percentile of wins. The signal flagged 42 of 53 readable faults and 12 of 120 wins. A further 37 faults were unreadable. Of 51 comparisons with opposite awards, it flagged just the loss 36 times and just the win once. Restricting to the two restarted camera paths gave 12 and one of 18. Comparisons share launches. The initial review informed signal choice.

Change the dynamic features of the learned arm's desired effects, compensating the requested reference for the new tracking offset to preserve desired joint position. Each row uses the same feedback law. Actual movement and paddle speed may differ from the request.

| Multiplier | Legal / 93 | Stable | Saved | Lost | Stable saves |
|---|---:|---:|---:|---:|---:|
| .50 | 60 | 49 | 6 | 6 | 1 |
| .75 | 59 | 50 | 3 | 4 | 1 |
| 1 | 60 | 52 | 0 | 0 | 0 |
| 1.25 | 61 | 49 | 4 | 3 | 2 |
| 1.50 | 58 | 46 | 5 | 7 | 2 |

Only four failures could be rescued by any single choice at all three heights, two in each half. Three could be rescued by increases. Five required. Stop velocity scaling. The first audit invocation lacked training IDs for the inherited overlap check. Reconstructed those from source rows and reran verification. Run `python -m scripts.continual.native_batch velocity_authority 0 1 2 3` then `python -m scripts.continual.velocity_authority_score`. Primary implementation and verification, 74.11 CPU seconds.
