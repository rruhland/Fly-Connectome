# CL362 · Avoiding collapse did not raise the performance frontier

[Protocol](PROTOCOL.md) · [Active players](../../scripts/continual/live_credit.py) · [Verification](../../scripts/continual/live_credit_score.py) · [Scores](results.json) · [Tests](../../tests/test_live_credit.py)

Repeat the CL349 center and CL359 accumulated depth feedback players on the same 24 starts. Change only the uncertainty assigned to optical crossing errors. CL361 reduces the influence of a particular direction in observation space. The earlier CL339 scalar control downweights the entire measurement using its timing residual. Every role can learn immediately and carries all updates between starts. No injected errors or selected omissions.

| Motor and optical update | Total | Median | Immediate failures | Best |
|---|---:|---:|---:|---:|
| Center original | 55 | 2 | 6 | 12 |
| Center frozen | 51 | 1.5 | 6 | 7 |
| Center directional | 41 | 1.5 | 4 | 6 |
| Center scalar | 48 | 2 | 6 | 6 |
| Depth feedback original | 16 | 0 | 16 | 4 |
| Fixed dose and frozen table | 51 | 2 | 3 | 6 |
| Depth feedback directional | 49 | 1 | 3 | 7 |
| Depth feedback scalar | 48 | 2 | 2 | 5 |

The last two players received 56 and 57 warnings, respectively, producing 53 and 55 visible depth labels. Both avoided the long collapse and neither beat the 51 returns from fixed frozen or latest-dose feedback. The optical errors seen by each arm can differ almost immediately. This design measures active behavior. [CL360](../cl360_one_observation/README.md) isolated the effect of the one selected write, while [CL361](../cl361_credit_direction/README.md) compared updates given identical bad experiences.

**Stop these combinations.** The scalar depth player came closest to the opening target with two failures. None approaches the requested median. Lower error on short conditional tests gives limited guidance for whole games. See the [stage and shot audit](../cl363_rally_losses/README.md) for which arrivals still fail.

Relative to its original update, directional center regained two openings with no direct opening loss yet shortened nine streaks and lost 14 returns overall. Directional depth feedback regained 15 openings and displaced two against CL359 accumulated, but when compared to fixed frozen it regained one and displaced one. Its total advantage of five in the first twelve games became a deficit of seven over the last twelve. Across 186 legal returns the opponent missed once, with a replacement serve preserving a count of one. This limited repeated sample cannot verify a 99% response probability.

All 96 completed games passed reissue and native replay. Four policy decisions out of 30,181 exceeded 16.67 ms. With concurrent camera processing there were 5,919 overruns. These simulation timings cannot establish hardware readiness. Successful worker CPU 1,385.24 seconds. In the CL161 environment run `python -m scripts.continual.native_batch live_credit 0 1 2 3` then slots 4–7 in a scratch checkout. Reissue and score using `python -m scripts.continual.live_credit_score`.
