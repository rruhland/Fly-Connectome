# CL654 · The two-return loss followed the arm memory

[Protocol](PROTOCOL.md) · [Live exchange](../../scripts/continual/exchange_play.py) · [Scorer](../../scripts/continual/exchange_play_score.py) · [Results](results.json) · [Tests](../../tests/test_moving_forecast.py)

After the first eight [CL651](../cl651_fresh_motion/README.md) games, the only changed movement came from revising a shot that both players missed. Transplant the arm regression and its sample count once, immediately after this game. Leave the visual policy and all other state in place. Continue updating from each player's own actions on three more complete starts. All games use the original feed assignments. This is one selected interference case.

| Visual policy | Arm memory after start 8 | Returns on starts 9, 10, 11 |
|---|---|---|
| Twice | Its own | 1, 2, 2 |
| Twice | Carry's | **1, 2, 4** |
| Carry | Its own | 1, 2, 4 |
| Carry | Twice's | **1, 2, 2** |

The original histories differed by 1,815 scalar training labels as well as their contents. Both new continuations exactly matched the donor through games 9 and 10. Carry followed twice for the whole of game 11. Twice followed carry for 454 ticks of that game, then changed the fifth movement and failed it. Both directions therefore moved the deficit with the earlier arm experience. The criterion passed. The intervention isolates the combined influence of the changed motion, resulting observations, episode length and downstream updates. It does not tell us which joint or training label was harmful. There was no separate negative reward update here. The arm was trained to reproduce what it had done on successful and failed movements alike.

All six new games passed independent native replay and exact public command reissue. Run `python -m scripts.continual.native_batch exchange_play 0 1`, repeat with 2 and 3, then `python -m scripts.continual.exchange_play_score`. Primary intervention and verification, 54.19 CPU seconds.
