# CL1291 · Wait for an expiring read before measured reacquisition

[Protocol](PROTOCOL.md) · [Generation](../../scripts/continual/last_read.py) · [Verification](../../scripts/continual/last_read_score.py) · [Tests](../../tests/test_track_loss.py) · [Results](results.json)

Reuse [CL1289](../cl1289_reacquire_play/README.md) only on the last delivered frame of the tick, when no ordinary velocity packet has been received on that tick and the old observation would expire. No timeout or release changes. All other valid measurements still reach the controller normally. [CL1288](../cl1288_track_loss/README.md) scoring, 32 releases, four held controls per stream and one missed activation in each. Zero activations on the holds.

| Condition | Early stops | Second | Pair | Triple | Hits | Median |
|---|---:|---:|---:|---:|---:|---:|
| Side ball loss | 26 | 13 | 5 | 2 | 23 | 0 |
| Recover, freeze joint updates after setup | 17 | 16 | 9 | 3 | 30 | .5 |
| Recover, continue joint updates | 17 | 16 | 10 | 3 | 33 | .5 |
| All delivery loss | 26 | 14 | 5 | 2 | 24 | 0 |
| Recover, continue joint updates | 17 | 17 | 10 | 3 | 34 | 1 |
| No added loss | 3 | 26 | 20 | 4 | 55 | 2 |
| Recover, continue joint updates | 1 | 26 | 19 | 4 | 55 | 2 |

Each interrupted condition with updates gained five pairs without displacing any compared with omission. In the absence of artificial losses two measurements were recovered, but the pair on 125315 was lost. Both interruption regimes still added a sustained movement warning on 125322. Matched rapid turns changed from 1.19 to 1.97/s with missing side ball and 1.59 to 1.32/s with delivery loss. Do not adopt. Tracking improvements can expose an otherwise inactive arm to faster reversals.

Joint learning in the ball-loss comparison after setup saved two pairs and displaced one, with hit changes of 0, −1, +1, +3 by setup, four hits vs three on the first offers and 29 vs 27 later. Both detected 13 additional measurements. No net hit advantage outside the strongest room. Keep the component comparison. Stop tuning recognition time against this roster. The real recordings warrant a different emphasis on visible but distorted measurements and the arm response during short flights.

Run `python -m scripts.continual.native_batch last_read 0 1 2 3` then `python -m scripts.continual.last_read_score`. Reported Python CPU 660.52 s generation and 193.00 s verification.
