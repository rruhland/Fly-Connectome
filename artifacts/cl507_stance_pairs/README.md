# CL507 · Carrying movement between starting postures

[Plan](PROTOCOL.md) · [Fit and native trials](../../scripts/continual/stance_pairs.py) · [Verification](../../scripts/continual/stance_pairs_score.py) · [Results](results.json) · [Tests](../../tests/test_scatter.py)

The table_training_source agent independently found the matched starting postures in [CL292](../cl292_stroke_options/README.md). Use only panel A. Its 55 earned arrivals on 15 launches have disjoint IDs from the CL463 roster. Regenerated the 55 original first choices and verified against CL261. For 36 arrivals the first acceptable movement by original rank was stable from both starts. The largest initial reference difference per pair had median .304 rad and fell below numerical precision across all axes by median tick 11. References describe requested angles. The physical encoders can lag.

Use pair differences to estimate how much of the initial reference difference persists for each joint over time. Retrieve 32 examples by public arrival and interpolate their absolute references, factoring out initial posture. Issue rates to track those references from the current requested angle. This test runs the reference updates in advance for fixed native comparisons. There is no further sensor feedback after the cue. New movements have no direction request. This is a supervised movement test.

| Legal / stable | A, 77 | B, 84 |
|---|---:|---:|
| CL467 original | 53 / 49 | 60 / 56 |
| Paired | 43 / 30 | 48 / 35 |
| Single | 41 / 31 | 45 / 35 |
| Shuffled posture pairing | 5 / 3 | 7 / 5 |
| Relative increments | 10 / 5 | 10 / 4 |
| Nearest absolute | 25 / 22 | 32 / 29 |

Paired saved three and displaced 13 in A, saved three and displaced 15 in B. No stable rescue of the CL501 flagged offers. Stop. Matching improved legality over single but cost one stable return. The two histories overlap. No active median change.

[ACT execution code](https://github.com/tonyzhaozh/act/blob/main/imitate_episodes.py) combines absolute joint predictions from overlapping action chunks and drives the current target. Here the aggregation is over matched experience with a single cue. [DAgger, section 3](https://proceedings.mlr.press/v15/ross11a.html) motivates collecting labels on the learner's own state distribution. This comparison used different starting poses from an earlier policy. Next test whether the new learner's own rare arrivals admit a stable solution before acquiring examples there. Keep teacher work offline and split training and evaluation by entire launches.

Use CL467 settings and `python -m scripts.continual.native_batch stance_pairs 0 1 2 3` then `python -m scripts.continual.stance_pairs_score`. Primary implementation and grading, independent archive and reconstruction checks from table_training_source. 1,724 branches in 79.32 worker CPU seconds and 40.61 seconds elapsed.
