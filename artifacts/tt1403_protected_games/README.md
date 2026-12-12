# Three opponents with the same earlier experience

[TT1402](../tt1402_prior_memory/README.md) supplies a frozen memory of ordinary outcomes and TT1396 supplies the frozen block. TT994 continues its ordinary updates within and across all 12 starts of each panel. Each opponent starts a separate continuation of the same original checkpoint. No request data, simulation state or planning enters stroke selection. The deployment file contains only historical measurements, labels and feature scales. All launch IDs of the tests, including continuation IDs, were checked against the memory source.

| Opponent | Plan | Full games |
|---|---|---|
| TT1366 reactive spin | [Protocol](1366/protocol.json) | [Scores](1366/fixed.json) |
| TT1189 early reply | [Protocol](1189/protocol.json) | [Scores](1189/fixed.json) |
| TT1251 mixed pressure | [Protocol](1251/protocol.json) | [Scores](1251/fixed.json) |

These are three repetitions of one 12-start historical deck. TT1389 had already tested some of the TT1189 and TT1251 approaches. The observed trigger counts informed enrollment. No qualification or new independent online learning claim.

[Runner](../../scripts/experimental/tt1403_protected_games.py) · [Verification and results](../tt1404_protected_audit/README.md)
