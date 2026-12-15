# CL265 · Predicting the difficulty of a shot did not improve action ranking

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/depth_transfer.py) · [Scoring](../../scripts/continual/depth_score.py) · [Results](results.json) · [Error analysis](../../scripts/continual/depth_contrast.py) · [Decomposition](contrast.json)

Change the objective to landing short or deep. A legal return earns one point and the requested half by depth adds another. Reuse only the ordinary-physics actions in CL261, with whole launches separated between practice and test. The earlier group provides paired practice for each of five direct movements. At test only the chosen movement's legal and target awards update memory. Counterfactual movements never enter the test feedback. The two schedules reverse the order of the goals on the same arrivals. Values are their means. Historical prefixes stay fixed even when an alternative would end the rally.

The one-step outcome vector separates task value from the observation of what happened. Related work includes [Barreto et al. on successor features](https://arxiv.org/abs/1606.05312), a [public implementation](https://github.com/eriknikulski/sf-ql/blob/master/sf_ql/algorithms/sfq_learning.py), and [Shanahan et al. on local memories](https://github.com/google-deepmind/deepmind-research/tree/master/continual_learning). Here each feature is a category of the current outcome. There is no temporal bootstrap. We use local frequencies with a global prior and a fixed camera and body encoding.

| Rule | Legal A / 55 | Target A | Points A | Legal B / 30 | Target B | Points B |
|---|---:|---:|---:|---:|---:|---:|
| Original | 40 | 20 | 60 | 17 | 8.5 | 25.5 |
| Shared online | 41 | 23.5 | 64.5 | 17.5 | 9.5 | 27 |
| Frozen | 39 | 19.5 | 58.5 | 17.5 | 9 | 26.5 |
| Global action counts | 40 | 24 | 64 | 17.5 | 10.5 | 28 |
| Clear on change | 39 | 19 | 58 | 17 | 9 | 26 |
| Cold | 35 | 20.5 | 55.5 | 16.5 | 8.5 | 25 |
| Best fixed action per goal in hindsight | 40 | 27.5 | 67.5 | 18 | 10 | 28 |
| Best per shot in hindsight | 42 | 32 | 74 | 21 | 15.5 | 36.5 |

**Stop this action selector.** The local prior improved held log loss over global counts on A (.945 vs 1.029) and B (.951 vs 1.028), but points were lower than global on B. Shared memory scored 2.5 and 2 hits on the first five after the switch vs 2.5 and 1 for separate goal memory and 4.5 and 1.5 cold. On B, failure-only updates matched full points.

## Exploratory decomposition

Split the three-category prediction error into its mean across movements for the same arrival and the remaining action-specific differences. Their squared norms sum to the Brier score. The local model's mean component improved on both A (.270 vs .350) and B (.281 vs .350). Its action component worsened on both A (.288 vs .280) and B (.290 vs .284). This distinction matters for selection because a common shift cannot change which movement maximizes the score. On 22 of 85 arrivals every movement failed. The rate-only and combined alternatives shared the same outcome category on 75 of 85 arrivals.

Under CL161 settings run python -m scripts.continual.depth_score and python -m scripts.continual.depth_contrast. Scoring took .80 CPU seconds. The matched native trials are charged to CL261.
