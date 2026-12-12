# Native check of the selective intercept response

Replay every TT804 fixed trigger in the first 30 opportunities of the three historical rosters. Verify the actual joint prefix, then execute TT788, TT803 coupled and its opposite from the same cue +10 state. Use native feedback and reissue the altered tapes. The deployed decision uses only an anticipated radius of at least 70 mm and either a projected range under 2.35 m or absolute width over 30 cm. Those criteria were chosen after seeing historical examples.

| Matched approaches | Original | Directed | Reverse | Saved | Lost |
|---|---:|---:|---:|---:|---:|
| TT775 / 11 | 5 | 5 | 2 | 1 | 1 |
| TT783 / 13 | 8 | 10 | 2 | 2 | 0 |
| TT786 / 10 | 3 | 6 | 0 | 3 | 0 |
| Total / 34 | 16 | 21 | 4 | 6 | 1 |
| Lateral subset / 21 | 10 | 14 | 4 | 4 | 0 |

**Advance to whole historical games.** The one opening stayed legal. All six gains and the loss were paired on the actual incoming trajectory. No streak lengths can be inferred from these branches. Execution took 295.71 worker CPU seconds.

[Protocol](protocol.json) · [Report and hashes](summary.json) · [Code](../../scripts/experimental/tt805_native_intercept.py). Run `python -m scripts.experimental.tt805_native_intercept 0` through slot 3, then use `report`.
