# CL194 · Online outcomes taught a correction that worked after the grip reversed

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/visual_mapping.py) · [Trial](../../scripts/continual/visual_trial.py) · [Score](../../scripts/continual/visual_mapping_score.py) · [Results](results.json)

In simulation, show the arm wrist images of three grips from paired views without telling it which turn of the hand corrects them. Sort image groups by blade area. Fit an axis from the silhouettes while separating the change between views. Keep seven possible mappings between this image coordinate and the required correction, including the two orientations and no correction. A chosen stroke gives two bits, legal return and requested half. Use their likelihood under each mapping to update the probabilities. One gain estimate can transfer across different shots and grip reversals. The player inherits an external optical forecast, seven direct TT2051 wrist variants and the CL132 response learned on 87 separate arrivals. It does not learn table tennis from scratch.

### Full sequence

Six launches on one .18 rad twist, eleven on the opposite and six back on the first. Each cell is mean requested-half hits / legal returns. The 32 earlier training schedules and eight combinations of starting grip and goal sequence all reuse the same 55 and 41 simulated arrivals on 23 launches per group. Archives of fixed cuts cannot measure rally length.

| Player | Later 55 | Earned stand 41 |
|---|---:|---:|
| Learn mapping | 18.39 / 31.02 | 10.09 / 16.88 |
| Frozen initial belief | 7.91 / 16.79 | 4.55 / 9.64 |
| No correction | 6.52 / 17.91 | 2.91 / 9.34 |
| Reset at grip change | 17.03 / 29.10 | 9.00 / 15.27 |
| Wins only | 17.52 / 29.56 | 9.93 / 16.63 |
| Faults only | 13.12 / 23.65 | 6.32 / 11.32 |
| Only legality visible | 17.14 / 29.79 | 8.38 / 15.43 |
| Last observation | 13.65 / 25.30 | 6.07 / 11.83 |
| Randomize image sign during update | 5.96 / 11.93 | 3.33 / 5.92 |
| CL132 without wrist images | 13.73 / 24.91 | 7.41 / 13.29 |
| Simple sign from last legal side | 15.88 / 26.99 | 9.36 / 15.98 |
| Prior CL071 image and reward training | 19.81 / 33.00 | 11.18 / 18.45 |

The learner reproduced the three historical controls exactly. It gained 15.64 and 9.24 targets while losing 3.77 and 2.07 vs no correction. Mean target counts across all three starting heights were 12.09 and 7.69. It learned slowly on the first five, averaging .59 and .91 targets vs 1.51 and 1.77 with prior calibration. Prior calibration remains stronger. These passive wrist views are from CL071's compact camera with simulated blade masks. They do not test wrist-only ball tracking or a real mount.

### Transfer without another update

Freeze after the first six launches and replay only the remaining 44 and 30 arrivals. On the previously unseen opposite large grip, targets rose from 5.29 to 15.15 and from 2.27 to 7.98 vs no correction. At the two smaller twists the learner got 17.11 and 16.35 vs 14.62 and 14.48 on later arrivals, and 9.63 and 9.34 vs 8.05 and 7.42 on earned. Neutral cost .43 and .30 mean hits. The mapping gate passed.

**Both-signal gate missed.** Removing each signal reduced totals. But deleting the last update immediately before each different launch showed no direct gain from a win on earned inputs. These boundaries overrepresent failures. Under neutral grip and ordinary action, just 1 of 23 final earned shots succeeded vs 18 of 18 nonfinal. On later inputs it was 13 of 23 vs 18 of 32. The learned policy's boundary results also skewed toward faults. In both panels, immediate fault updates displaced slightly more targets than they gained. Test isolated writes on distinct launches without conditioning on how a rally ended.

Run `python -m scripts.continual.visual_trial` and `python -m scripts.continual.visual_mapping_score`. CPU 7.28 seconds including 5.76 for inputs and model fitting. A scoring check caught inconsistent array axes in the first boundary comparison before any scores were read. The corrected recount uses all 22 boundaries in each scenario.
