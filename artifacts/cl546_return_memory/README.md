# CL546 · One drop changed the commands and preserved nominal table results

[Protocol](PROTOCOL.md) · [Memory transfer](../../scripts/continual/return_memory.py) · [Verifier](../../scripts/continual/return_memory_score.py) · [Evidence](results.json) · [Tests](../../tests/test_feedback_forks.py)

The newly acquired inverse won 46 of 93 matched attempts compared with 29 from an empty inverse. It gained 24 and displaced seven, +13 and +4 across the two halves, +13 after removing the launch with the largest gain. **Neither drop changed any nominal legal outcome.** The second drop lost one under the 1 mm stress test. Neither triggered the short interference criterion.

| Common CL413 goal supplier | Overlapping training pairs | Legal | All three trials | Different nominal actions vs before on offers | Different rounded references |
|---|---:|---:|---:|---:|---:|
| Empty inverse | 0 | 29 | 14 | – | – |
| Recent table history | 235,125 | 46 | 35 | – | – |
| Then A lower drop | 279,365 | 46 | 35 | 93 | 93 |
| Then B upper drop | 256,325 | 46 | 34 | 93 | 92 |

Recover each post-drop inverse independently, reissuing the actual [CL545](../cl545_recent_table/PROTOCOL.md) actions with the early encoder schedule. Clear short-term joint history at the start of each offer and use the carried regression statistics without updates for this probe. Use current joint readings on every branch. Keep the same assisted table goals. The recorded reference comparisons round after integration at 4,096 counts per turn. Peak absolute differences before rounding were 1.29 and 1.58 counts. Rounding is a resolution diagnostic. The native table trials used the original continuous actions. As in CL524 the bounce inverse updates on its internal motor proposals, which may differ from the actual quantized writes.

This tests one learned component on familiar starts. It learned alongside CL540, whose visits to this roster overlap the evaluation. The player that generated the 69 original returns was CL486. It uses different movement generation and optics. Neither the recent inverse nor the assisted goal supplier matches that performance. Changes that spare nominal returns are also small. Strong adaptation, memory after extended interference and end-to-end return to the live game remain open.

Use CL544 settings and complete the CL545 initial pair first. Run `python -m scripts.continual.native_batch return_memory 0 1 2 3` and `python -m scripts.continual.return_memory_score`. Reissued all 20,508 nominal commands and checked native outcomes on the baseline and both stress directions for nominal winners. Primary, 94.76 worker CPU seconds, 48.62 seconds elapsed.
