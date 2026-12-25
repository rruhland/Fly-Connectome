# CL1060 · Added memory biased the first actions

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/body_credit.py) · [Results](results.json) · [Tests](../../tests/test_body_games.py)

Reissue all four [CL1059](../cl1059_body_games/README.md) observation histories. For each acting policy feed all memory conditions its previous issued commands and observed positions. Update on its entire history. Check its own recorded predictions exactly on every moving write. Use the actual drive and reference only after prediction for evaluation. A separate diagnostic supplies the correct one of four bounce lessons by setup identity. Average per game, then over the four paths on each of 12 launches.

| Evidence | Gain MAE first four moving commands | Next 12 | Later | Initial reference MAE, degrees |
|---|---:|---:|---:|---:|
| Combined | .301 | .192 | .053 | .488 |
| Table | .311 | .217 | .058 | .503 |
| Fixed set of bounce lessons | .290 | .183 | .053 | .474 |
| No long-term response memory | .283 | .237 | .078 | .480 |
| Known matching lesson, diagnosis | .156 | .102 | .048 | .253 |

**The experience had useful information, but selecting it was difficult before seeing motion.** Adding prior table games reduced initial gain error on only two of 12 launches relative to keeping bounce lessons. After the first 16 steps their errors were close. Terminal shoulder gain estimates had .121 mean absolute error vs .009 elbow and .020 wrist pitch. Shoulder estimates differed widely even on the same drive. Reusing these errors may distort the next prior.

The active policies had already issued materially different commands on the first tick of every opening stroke. There is no substantial common command prefix once that stroke starts. These matched estimates separate evidence quality from the distribution of subsequent shots. They cannot explain the 19-return difference causally. [CL1061](../cl1061_opening_sample/README.md) tests whether observing real motion of the simulated joints before play can reduce the discrepancy without a setup label.

Run `python -m scripts.continual.body_credit`. Recorded Python work 3.72 CPU seconds.
