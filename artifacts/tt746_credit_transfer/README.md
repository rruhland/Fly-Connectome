# Test earlier experience on separate games

**Carry beat reset by five on first attempts and missed the transfer gate.** The gain over unchanged TT742 was two, one short of the required three. It gave up one opening and retained 334 of 349 earlier receipts against a minimum of 336. Stop this rule. Every grade here comes from nominal rehearsal on historical public approaches.

| TT710 course | Legal / 344 | Gained vs TT742 | Lost | Opening wins / 24 |
|---|---:|---:|---:|---:|
| TT708 drive | 318 | 13 | 16 | 18 |
| TT742 | 321 | 0 | 0 | 19 |
| Frozen TT745 edits | 321 | 4 | 4 | 18 |
| Reset before course, first attempts | 318 | 3 | 6 | 16 |
| Carry from TT745, first attempts | 323 | 5 | 3 | 18 |
| Repeat with reset learner | 328 | 14 | 7 | 21 |
| Repeat with carried learner | 334 | 17 | 4 | 21 |

Reconstruct every TT745 edit and its cumulative exposure to paid shots from TT708. Continue the same update rule on the historical TT710 shots in order. Reset starts with all 960 multipliers at one and no accumulated exposure. Carry starts with nine suppressed demonstrations, four amplified and all previously earned exposure. Each receives its own first attempt outcomes and training retries.

At the end, reissue each trained policy on the original 349 receipts. Carry lost six TT745 wins but gained two, finishing at 334. Reset lost 13 and gained three, finishing at 328. Earlier experience helped performance on repeated shots here. The current evidence does not establish reliable acceleration in new games.

Acquisition cost 54.7 worker CPU seconds for carry and 64.6 for reset. Comparison and retention grades took 165.8 and the main process 11.4. No fresh launches. [TT747](../tt747_rolling_games/README.md) checks the underlying TT742 movement without edits in actual native games.

[Protocol](protocol.json) · [Grades and ledgers](summary.json) · [Implementation](../../scripts/experimental/tt746_credit_transfer.py)

```bash
python -m scripts.experimental.tt746_credit_transfer run
```
