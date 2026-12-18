# CL566 · Three more opportunities including one complete miss

[Protocol](PROTOCOL.md) · [Native audit](../../scripts/continual/contact_retest.py) · [Trace check](../../scripts/continual/contact_retest_score.py) · [Evidence](results.json) · [Pilot](../cl565_edge_teacher/README.md)

Run the unchanged CL565 nominal disk control on every remaining CL486 terminal failure. Movements use only the nominal contact response during fitting. Final selection still uses all three heights. A fourth and fifth check at ±.5 mm assess sensitivity to the [native table bounce](../cl514_phase_cost/README.md). These familiar decisions are different from the four used to choose the control.

| Original result | Cases | Any nominal success | CL513 three heights | New three heights | Selected passes all five |
|---|---:|---:|---:|---:|---:|
| Hit, then failed | 15 | 15 | 7 | 9 | 4 |
| Missed entirely | 5 | 1 | 0 | 1 | 1 |
| Total | 20 | 16 | 7 | 10 | 5 |

Every old three-height opportunity was retained. Added 5586, 3489 and 4491. Only 4491 passed both intermediate checks among the additions. That was an original complete miss. Across pilot and audit together, the nominal teacher found a stable movement for 14 of 24 previous losses vs nine under CL513. Nine of its selected movements passed five heights, including all four used in choosing this teacher. The remaining 20 failed the threshold of nine five-height successes. **Keep the contact diagnosis. Do not use this teacher for broad training.** Four complete misses remain outside its nominal coverage. The search consumes simulator truth, replayed later actions and thousands of native branches. No learned selection, continued rally or median gain is established.

Run `python -m scripts.continual.native_batch contact_retest 0 1 2 3` then `python -m scripts.continual.contact_retest_score`. Verified the original hit and legal outcomes and reconstructed every proposal from its stored response. Primary, 188.57 CPU seconds.
