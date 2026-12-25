# CL1059 · Mixing table experience into the arm memory cost 19 returns

[Protocol](PROTOCOL.md) · [Agent](../../scripts/continual/body_games.py) · [Replay audit](../../scripts/continual/body_games_score.py) · [Results](results.json)

Run one stream of 12 complete games per condition on the CL523 roster. Use one of the four [CL1057](../cl1057_body_crossover/README.md) drives from the start through every recovery and re-serve. Change it between games. The player receives no drive label or applied reference after home. It infers responses from sent commands and resulting encoder measurements. It starts each game with one broad candidate plus stored per-episode likelihoods. Each candidate links the three pitch joints. Weight the candidates by how well they explain motion so far, then use the mean of the resulting strength distribution to issue a bounded command.

| Response evidence available at the next start | First / middle / last four | Total | Median | Immediate faults | Best |
|---|---|---:|---:|---:|---:|
| Four bounce movements and previous table games | 9 / 5 / 4 | 18 | 2 | 2 | 3 |
| Previous table games only | 13 / 8 / 4 | 25 | 2 | 2 | 6 |
| Four bounce movements only | 18 / 15 / 4 | 37 | 2 | 2 | 12 |
| No previous movements | 8 / 9 / 5 | 22 | 2 | 1 | 3 |

All conditions continue updating the current response during each game and retain the original online optical learner. The fixed set of four experiences is the strongest total. Its advantage over combined memory came from starts 2, 4 and 7. None of the other nine scores changed. Its errors were still large early on. See [the matched reissue](../cl1060_body_credit/README.md). The 12-start roster cannot establish broad superiority, new skill acquisition or milestone performance.

Mean number of reversals within the first 20 observations of the opening attempt was .42, .75, .67 and 2.42 respectively. Median jerk per speed was 1120, 1077, 1218 and 1244 per second squared. These short windows exclude most recovery. The same combined memory with the fewest turns had the worst score.

**All 48 games independently replayed to arm failure.** The opponent replied to 18/18, 24/25, 36/37 and 22/22 shots respectively. Counts survived missed replies and replacement serves. Across the combined arm 12 replies changed multiple dimensions and five did so repeatedly. No alternate index used. No 99% reliability claim. The changes compared with CL1057 include starting the perturbation before the first write, mean instead of modal gain, four unlabeled priors, linked joints and live feedback through recovery. The discrepancy cannot be assigned solely to retrieval.

Run `python -m scripts.continual.native_batch body_games 0 1 2 3` then slots 4–7 and `python -m scripts.continual.body_games_score`. Recorded Python work 494.83 CPU seconds.
