# CL517 · First drops after correcting exposure time

[Plan](PROTOCOL.md) · [Controller comparisons](../../scripts/continual/clock_transfer.py) · [Reissue](../../scripts/continual/clock_transfer_score.py) · [Evidence](results.json) · [Tests](../../tests/test_rebound_authority.py)

Four new starts at two heights with both lateral and vertical motion. Two releases repeat across the elevated and shifted rigs. The latter also changes actuator gain, delay, tool and ball dynamics. Every active arm retains a table-derived reciprocal response with no explicit height or lateral request. The motor assumes registered views, gravity, a level contact plane, an initial posture and a kinematic map. Each trial starts before any drop experience from the same [CL448](../cl448_table_snapshot/README.md) table checkpoint except the cold inverse. The condition and release fields override the original fixture template.

| Consecutive qualified flights | High lower | High upper | Shifted lower | Shifted upper | Total |
|---|---:|---:|---:|---:|---:|
| Online, exposure time | 22* | 17* | 10 | 15* | 64 |
| Online, prior clock | 6 | 6 | 6 | 6 | 24 |
| Frozen, exposure time | 22* | 13* | 7 | 17* | 59 |
| Cold inverse, exposure time | 8 | 9 | 4 | 4 | 25 |
| Stationary | 3 | 3 | 3 | 3 | 12 |

Asterisks indicate the simulation reached six seconds. A count measures the uninterrupted qualifying prefix. The simulation can continue after credit has stopped. Removing the strongest paired gain leaves +24 vs the prior clock, +25 vs cold, +33 vs stationary and +1 vs frozen. Online changed behavior vs frozen at ticks 162, 94, 32 and 142, all after contact one. Two gains, one tie and one loss of two vs frozen. This passes the small pilot. [CL521](../cl521_clock_controls/README.md) did not confirm a consistent online advantage. Preserve the timestamp correction and the table inverse. Further evidence is needed for continual improvement.

All online first driven changes occurred at 166.7 ms before contacts at 208–219 ms. The sampled blade-to-gripper gap fell to 2.54 mm. Online policy p99 reached 7.55 ms and every rendered tick missed 16.67 ms. These are simulation-only results. No fixture safety or real-time physical claim.

Use CL505 settings and private profile. Run `python -m scripts.continual.native_batch clock_transfer 0 1 2 3` then `python -m scripts.continual.clock_transfer_score`. Primary, 564.56 worker CPU seconds in 173.05 seconds elapsed.
