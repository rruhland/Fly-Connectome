# CL1080 · More accurate rebound forecasts cost two pairs

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/relative_rebound.cjs) · [Sessions](../../scripts/continual/relative_rebound.py) · [Replay](../../scripts/continual/relative_rebound_score.py) · [Results](results.json) · [Tests](../../tests/test_paired_rebound.py)

**Keep the earlier player.** Four new simulated histories had eight supervised drops and a held descent each. The provisional rebound estimate uses [CL1079](../cl1079_paired_rebound/README.md) after observing a flight. Revise the estimate before the motor computes the next command. The body, visual and flight learners continue updating, with the same action limits. The displaced variant uses the CL1072 startup two slots away. The first cue is unchanged. The scoring program checks each player's camera lessons, reissues the entire session and independently verifies each correction from the encoder history and optical requests.

| Method | Launch MAE (mm/s) | Arrival MAE (ms) | Pairs / 32 | Through fourth | Active hits | Later pairs / 28 |
|---|---:|---:|---:|---:|---:|---:|
| Both | 67.2 | 21.9 | 13 | 8 | 57 | 12 |
| Speed only | 104.1 | 26.7 | 16 | 10 | 62 | 14 |
| Incoming only | 93.9 | 23.9 | 15 | 9 | 57 | 14 |
| Both, displaced | 116.3 | 27.3 | 14 | 8 | 55 | 13 |
| Original | 114.8 | 27.8 | 15 | 9 | 59 | 14 |

The error columns use the original player's identical histories at the first provisional third-contact cue. There were 26 cues, 25 launches at contact two and 23 third contact times. Play columns use separate closed loops. First drops gave one pair for the combined and original methods, two for speed alone. Speed alone tied the original on later pairs. The extra pair came from one first offer and the gain has no replication. Every method missed six starts, reached at most five consecutive active strikes and flagged three preparation movements. No early writes or held activations. Contact one was passive. The two-second horizon can truncate longer runs.

The combined player used 101 of 102 provisional corrections across all flights. It preserved all pairs on the fast and rigid setups and lost 108013 and 108014 on the mixed one. On 108013 speed at contact three fell from 115 to 30 mm/s. On 108014 there was no third contact. All players scored zero pairs on the slow setup. Matched later measured rapid turns fell from 2.91/s to 2.65/s and jerk per speed from 642 to 630 per second squared. The behavioral cost despite improved predictions calls for checking what the arm can still do when a forecast arrives. [CL1081](../cl1081_desk_coverage/README.md) measures how representative these simulated flights are.

Run `python -m scripts.continual.native_batch relative_rebound 0 1 2 3` then `python -m scripts.continual.relative_rebound_score` in a scratch checkout. Python CPU 899.13 s generation and 208.50 s replay, excluding Node.
