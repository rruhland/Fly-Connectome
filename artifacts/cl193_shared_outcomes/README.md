# CL193 · A common prediction error did not carry to the next launch

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/shared_outcomes.py) · [Audit](../../scripts/continual/shared_score.py) · [Record](results.json)

Use the 11 historical movements from CL192 and the mixed policy as a twelfth choice. In practice withhold every other attempt from the same launch as the example being predicted. The projection onto the across-action mean residual explains 33.35% of residual second moment. Use the full matrix of error products to update other skills after a chosen outcome, with weight decreasing by distance in the public forecast. An independent learner uses the same diagonal. Conditioning a Gaussian process on the current reward becomes an incremental Cholesky calculation. The archives contain 103 practice arrivals on 63 launches, with simulated alternatives. Only the chosen outcome is revealed in each evaluation. The mixed action contains its own earlier optical training.

| Player | A legal / three heights | B legal / three heights | Retained practice count after A / B |
|---|---:|---:|---:|
| Mixed rule | 12 / 9 | 19 / 14 | 52 / 52 |
| Frozen or reset per launch | 16 / 12 | 18 / 15 | 72 / 72 |
| Independent updates | 13 / 10 | 18 / 14 | 69 / 70 |
| Shared updates | 13 / 10 | 18 / 14 | 69 / 70 |
| Wins only | 15 / 11 | 19 / 15 | 67 / 69 |
| Faults only | 14 / 11 | 19 / 15 | 72 / 70 |
| Cold scores | 13 / 10 | 18 / 14 | 45 / 52 |

The full learner gained zero and lost three relative to frozen in A and gained one and lost one in B. The first five scored three for both frozen and full on each panel. Removing just the last update changed one of 50 immediate next decisions, after a win in B, with no effect on the award. Cold still has access to all acquired motors. The practice recount uses the original examples and is an interference check.

At 13 and 12 transitions to a different launch, use only the preceding frozen decision and its reward to change predictions for the other actions. Mean squared error rose from .1079 to .1090 in A and fell from .1788 to .1766 in B. The independent model cannot change unchosen scores in this probe. Accumulated updates raised errors in both groups. Shuffling whole launches 128 times gave median 15 and 17, against 13 and 18 in archive order. These fixed cuts give no replicated advantage to this order. They cannot prove that real sequences lack exploitable change.

Stop this rule. Test a physical variable that persists across different inputs. Run `python -m scripts.continual.shared_score` to reconstruct results. Scoring and shuffles took 1.09 CPU seconds excluding loading and practice.
