# CL877 · Larger changes from replacing the longer predictions

[Conditional replay](../../scripts/continual/turn_source.py) · [Results](results.json) · [Tests](../../tests/test_turn_source.py)

Exploratory diagnosis of CL876. Reissue every command from public history. For each of the first 30 intervals at the opening request, recompute the command using the initial table coefficients only when the next requested effect lies in the specified range. Keep the actual target, references, command history, measured positions and velocities. Apply the same reference limits. Count sign changes in the resulting reference increments at the same 3°/s cutoff. The observed columns match the original reference reversal counts on all axes of every opening.

| Memory | Observed | Restore 1 tick | Restore 2 | Restore 1–2 | Restore 3–4 | Restore all |
|---|---:|---:|---:|---:|---:|---:|
| Original | 18 | 18 | 18 | 18 | 18 | 18 |
| Applied | 84 | 100 | 87 | 103 | 45 | 44 |
| Omit | 54 | 54 | 48 | 48 | 46 | 34 |
| Shift | 26 | 26 | 25 | 25 | 25 | 23 |

Replacing only three and four tick predictions reduced applied turns on the last six starts and tied on the first two. Across eight starts the shoulder changed from 40 to 21 and elbow from 36 to 16. This local check retains the exact state following every original action. It cannot predict actual movement or scores once the arm starts following a different path. [CL878](../cl878_horizon_read/PROTOCOL.md) tests that distinction in native games.

Run `python -m scripts.continual.turn_source` using the CL876 environment in a disposable copy. Recorded CPU 6.26 s.
