# CL287 · Extrapolating the relationship between blade image and wrist action

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/angle_relation.py) · [Evaluation](../../scripts/continual/angle_relation_score.py) · [Scores and histories](results.json)

Use a distribution over 24 hypotheses about the effect of the first observed tool and how quickly the effect changes with visible angle. A hypothesis contributes in proportion to how well it predicted each chosen award. No direction labels or known zero for this learner. The designed control gets the direction and a neutral calibration. The local controls use [CL286](../cl286_action_credit/README.md)'s original likelihood. Resetting to the practice distribution before every action is equivalent to freezing the visual learner. Table observations still accumulate in all rows.

| Legal returns / 240 | Complete | No visual practice | Missing positive | Missing negative | Neutral only |
|---|---:|---:|---:|---:|---:|
| Shared map | 128 | 118 | 129 | 127 | 123 |
| Frozen shared map | 128 | 113 | 122 | 128 | 113 |
| Local online | 122 | 109 | 121 | 119 | 117 |
| Local frozen | 128 | 113 | 122 | 119 | 113 |
| Wins throughout | 128 | 117 | 129 | 128 | 122 |
| Faults throughout | 113 | 112 | 113 | 113 | 112 |
| Symmetric likelihood | 128 | 119 | 128 | 124 | 122 |
| Ignore image | 112 | 96 | 103 | 112 | 106 |
| Shuffle practice | 119 | 118 | 128 | 92 | 123 |
| Designed geometry | 128 | — | 128 | 128 | 128 |

The shared rule agreed with the compensating action 202 and 225 times when one direction was missing, compared with 160 for each frozen local control. On the first pair of held-out observations in each schedule it made 21/36 and 19/36 versus 20 and 17 for frozen local. The extra online feedback relative to **frozen shared** saved seven and displaced zero for missing positive, saved one and displaced two for missing negative. Legal and exact compensation can disagree.

Starting with four neutral attempts, the learner made 49 in the first five decisions per schedule, 57 first after changes, 64 on revisits and 39/72 on initial pairs of unseen settings. It saved twelve and lost two relative to freezing, +8 after dropping the best launch. However, group gains were +8, +3 and −1. Without any visual practice they were +4, +1 and 0. **Fail the acquisition check.** Wins alone matched or beat full in three conditions and the designed control remains competitive. Stop here. There is no replicated advantage for both signs of feedback or a verified gain in rallies. These are the same 40 historical arrivals with six conditions each.

Run angle_relation_score in scripts.continual under CL161 settings. About 3.03 CPU seconds.
