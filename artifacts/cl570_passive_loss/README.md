# CL570 · Predicting a second rebound from the first

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/passive_loss.py) · [Verifier](../../scripts/continual/passive_loss_score.py) · [Evidence](results.json) · [Tests](../../tests/test_passive_loss.py)

The first visible rebound distinguished these two contact regimes. The observed ratio of vertical speeds ranged from .860 to .889 for damping .55 and .754 to .795 for damping 1.65. Estimates used only public measurements available by the third ascending packet, solving for the intersection of two vertical ballistic arcs at assumed gravity 9.81 m/s². A mixed packet immediately before the reversal was excluded. The ratio includes measurement error and tool dynamics.

| Mean absolute error of second launch speed (m/s) | First observation | Table .89977 | Constant .90 | Reversed update |
|---|---:|---:|---:|---:|
| All eight | .077 | .105 | .105 | .208 |
| Lower damping | .092 | .055 | .055 | .061 |
| Higher damping | .062 | .155 | .155 | .354 |
| High camera | .097 | .119 | .119 | .221 |
| Shifted camera | .057 | .091 | .091 | .194 |

All eight stationary starts yielded a second launch. Only the scorer used native second incoming speed, the same multiplier for each candidate, to isolate error in the response. A controller still has to infer its own incoming speed. The average gain survived removing the best case. The lower damping group lost to both table and reversed, so stop direct replacement. For each matched release, taking the worse error difference across the two damping values favored table. Each worker also runs its index plus four.

Use CL524 settings and run `python -m scripts.continual.native_batch passive_loss 0 1 2 3` then `python -m scripts.continual.passive_loss_score`. Recorded CPU seconds including verification were 80.24.
