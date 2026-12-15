# CL230 · Delayed outcome learning lost four immediate wins

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/delayed_credit.py) · [Additional native games](../../scripts/continual/credit_games.py) · [Scorer](../../scripts/continual/credit_score.py) · [Results](results.json) · [Tests](../../tests/test_delayed_credit.py)

[CL229](../cl229_previous_ball/README.md) found that choosing another already successful stroke sometimes prevented a miss one ball later. Remove that success filter. Let the learner choose between the two highest-ranked movements on **all 62 earned inputs** from [CL225](../cl225_path_games/README.md), including actions on which switching can cost the current rally. Score the chosen movement, then the unchanged player's return of the next actual physical reply. A fault ends the two-shot window. An opponent miss gets no following award. This is a sum over overlapping two-shot windows on recorded inputs. It is not a streak count.

The [native branches](../cl227_successors/README.md) supplied immediate outcomes. The second movement won on 32 inputs. CL229 provided 22 of these continuations. Reissue the missing ten with the actual opponent and two unchanged checks. All 12 new games passed native replay and action reconstruction. The physical opponent replied to 31/32 successful second movements, changing multiple properties 26 times and using zero fallback choices. The missing reply preserved the game count and the new serve did not score.

### Online rule

Use two outputs of a regularized linear model fitted by recursive least squares. Predict the immediate and following public awards from the current optical forecast and each practiced movement's rank, previous practice stability, transfer distance, activity, phase, joint changes and interactions. Choose the larger average predicted award with a .05 preference for the first movement. The prior uses only the original rank-one experiences of the opposite panel. Within a test panel, update on the chosen movement only and wait until two decisions later to admit its two outcomes. The immediate control gets the same schedule. Fixed exposure means future inputs still come from the original trajectory, even when the chosen action would end that rally. Hold the underlying CL225 observer fixed to the original online stream.

The two-step target follows the finite-horizon return in [RLax](https://github.com/google-deepmind/rlax/blob/main/rlax/_src/multistep.py) with no terminal bootstrap. The [Sutton and Barto chapter 12 examples](https://github.com/ShangtongZhang/reinforcement-learning-an-introduction/blob/master/chapter12/random_walk.py) illustrate updating previous decisions with eligibility traces. Here feedback is delayed explicitly and fit without differentiation. We did not run an eligibility-trace or policy-gradient algorithm.

### Results

Each cell gives immediate + following awards. The panels contain 38 and 24 recorded decisions respectively. The same panels exchange training and test roles.

| Decision rule | A | B | First five summed A / B |
|---|---:|---:|---:|
| First path | 23 + 11 | 11 + 4 | 4 / 5 |
| Second path | 20 + 9 | 12 + 3 | 2 / 2 |
| Prior frozen | 20 + 10 | 11 + 3 | 3 / 4 |
| Cold updating | 22 + 9 | 10 + 4 | 4 / 5 |
| Reset at launch | 20 + 10 | 11 + 3 | 3 / 4 |
| Immediate objective | 20 + 8 | 13 + 4 | 3 / 4 |
| Unrelated previous launch | 21 + 9 | 11 + 3 | 3 / 4 |
| Wins only | 20 + 10 | 12 + 4 | 3 / 5 |
| Faults only | 21 + 10 | 11 + 3 | 3 / 5 |
| Full online | 19 + 8 | 11 + 4 | 3 / 5 |

Rank alone and the latest rank reward always chose the first movement. The full rule chose the second 17 times on A, displacing four current wins and saving none. On B it switched once without a net gain. Stable immediate wins were 15/5 versus 17/5 for rank one. Returning to the earlier inputs after the stream retained 11 of 11 previous probe wins in one direction and 22 of 23 in the other. The earlier inputs are seen examples. Cold matched or exceeded the first-five results and neither selective update was worse on both panels.

**Stop the readout.** Hindsight summed bounds were 40 and 22 versus 34 and 15 for the first path. Even a perfect immediate choice can cover only 25/38 and 16/24. The rank-one prior lacks action contrasts. Extra future feedback may describe the difficulty of a launch rather than what changing a movement would do. The failed comparison does not establish that all delayed credit is harmful. A new mechanism should address the missing movements and learn from action differences before trying to trade an immediate award for a future one.

Run `python -m scripts.continual.credit_games` for missing groups and `python -m scripts.continual.credit_score` in the CL161 environment. New play, native replay and scoring used 214.38 worker CPU seconds. The earlier 22 continuations have already been charged to CL229.
