# CL379 · Bounded responses limit interference but still lose to simpler controls

[Plan](PROTOCOL.md) · [Weight updates](../../scripts/continual/bounded_response.py) · [Replay](../../scripts/continual/bounded_response_score.py) · [Measurements](results.json.gz)

For each joint, maintain likelihood weights over 36 combinations of travel cap, tracking gain and fraction of the current command influencing this interval. These are hypotheses inside one predictor. Each contributes a saturated movement and each packet updates the weights after prediction. For fixed weights and a shared reference, the next predicted angle cannot separate two starting angles further. All CL378 baseline labels and outputs replay exactly.

| Mean error (rad) | Normal | Shared | Pooled | Paired effect | Last displacement |
|---|---:|---:|---:|---:|---:|
| .045 follower | .0517 | .0309 | .0413 | .0532 | .0044 |
| Uniform mixture | .0951 | .0622 | .0786 | .0889 | .0102 |
| After one game | .0574 | .0383 | .0478 | .0677 | .0053 |
| After four | .0411 | .0736 | .0574 | .0830 | .0066 |
| After all 15 | .0234 | .0656 | .0445 | .0703 | .0061 |

There was improvement on familiar motion but deterioration on the changed movement. After independently updating on each wrist release, pooled table position errors ranged from .0549 to .0606 rad. Each was worse than the stored .0445. This measures predictive interference on the same command tapes.

| Wrist position error (mrad) | First 12 | All | A | B |
|---|---:|---:|---:|---:|
| Follower | 2.890 | 1.236 | 1.155 | 1.318 |
| Uniform | 1.876 | .912 | 1.055 | .769 |
| Frozen table | 2.139 | 1.307 | 1.345 | 1.269 |
| Carry and update | 2.117 | .793 | .752 | .833 |
| Cold updates | 1.862 | .746 | .715 | .777 |

Both transfer variants fail. The same six-tick wrist forecast error that was 41.421 mrad early with the CL378 recursive model is now 2.117, but using table history still carries a penalty against starting empty. Stop response estimation on these panels. No movement changed.

Run `python -m scripts.continual.bounded_response_score` using CL161 settings. 2.44 process CPU seconds after import. Median and p99 training prediction plus update 19 and 118 microseconds. Camera time excluded.
