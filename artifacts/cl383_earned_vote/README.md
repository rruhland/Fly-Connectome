# CL383 · The unweighted median transferred best on average

[Protocol](PROTOCOL.md) · [Update](../../scripts/continual/earned_vote.py) · [Practice and trials](../../scripts/continual/earned_vote_trials.py) · [Verification](../../scripts/continual/earned_vote_score.py) · [Records](results.json.gz)

For each practice offer randomly assign one recalled source among the five, observe just that source's legality and update the estimated advantage relative to the available sources. Use a centered one-hot vector and ridge regression, adapting the estimator in [Krishnamurthy, Wu and Syrgkanis (2018), Algorithm 1](https://raw.githubusercontent.com/mlresearch/v80/gh-pages/krishnamurthy18a/krishnamurthy18a.pdf) to uniform assignment. No adaptive sampling, confidence intervals or regret guarantee. Wrong credit assigns the same reward to an unchosen source. Reverse negates the estimated advantages. Shift the coordinate median command by the difference between a weighted and uniform proposal mean.

| Assignment seed | Wins after 1 / 10 / 30 / 70 practice exposures | Later test legal A / B | Stable | Saved / lost vs median |
|---|---:|---:|---:|---:|
| 383 | 1 / 6 / 17 / 38 | 21 / 25 | 43 | 1 / 3 |
| 384 | 1 / 4 / 19 / 44 | 22 / 27 | 42 | 1 / 0 |
| 385 | 1 / 6 / 20 / 44 | 22 / 26 | 41 | 1 / 1 |
| Unweighted median | — | 22 / 26 | 41 | 0 / 0 |
| Center | — | 18 / 22 | 37 | 1 / 9 |
| CL368 imitation | — | 20 / 21 | 32 | 2 / 9 |

Practice outcomes are recorded branches on common historical inputs. The random assignments did not influence which later inputs were presented. Each seed starts empty. Tests freeze those weights for 24 CL370 and 31 playable CL371 nominal openings on a disjoint set of launches. CL371 feed 12015 went long before any playable offer. The seeds share test inputs. Replacing all unseen outcomes with missing data reproduces the weights exactly.

Mean learned legal / stable reached 47.67 / 42, reverse 45.67 / 39.67 and wrong credit 46.33 / 38. The learned comparison failed against unweighted median. Stop source weighting. The median itself saved nine and displaced one center win, with 46 of 55 placed in the requested half. This warrants a full-game comparison of the direct readout. Only the subsequent game can test ongoing adaptation and recovery.

Under CL161 settings run `python -m scripts.continual.native_batch earned_vote_trials 0 1` then `python -m scripts.continual.earned_vote_score`. 1,756 branches, 60.03 worker CPU seconds in 43.00 s elapsed. The independent Sol 6.2 high review on CL381 located the paper, and the primary read its estimator and designed the motor comparison.
