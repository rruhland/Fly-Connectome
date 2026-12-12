# Fresh TT806 evaluation with continually updating timing

**The enrolled player failed both panel criteria.** It made a median of 15.5 and failed immediately twice. Five of 24 streaks reached 30, all compact. The nearest earlier comparison on historical games had a pooled median of 26 across 72 starts. No larger confirmation is warranted. The [method and preassignment](METHOD.md) were committed at 496024e6 before assessment.

| Same 24 assignments | Median | Compact | Lateral | Total | ≥30 | Zero | Best |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT806 online carry | 15.5 | 24.5 | 6.5 | 459 | 5 | 2 | 85 |
| Cold online | 15.5 | 22.5 | 6.5 | 649 | 4 | 2 | 305 |
| Reset timing each start | 15.5 | 22.5 | 6.5 | 649 | 4 | 2 | 305 |
| Locked warm timing | 15.5 | 24.5 | 6.5 | 459 | 5 | 2 | 85 |
| TT768 fixed trigger | 14 | 24.5 | 6.5 | 527 | 5 | 2 | 131 |
| Earlier TT788 online | 17.5 | 25.5 | 7.5 | 540 | 7 | 2 | 85 |
| TT553 | 2 | 2 | 2 | 74 | 0 | 6 | 14 |

In order the primary scored `85 7 55 16 19 4 0 1 0 17 34 1 20 15 57 2 18 4 29 10 18 6 30 11`. The immediate faults were launches 9620 and 5701. All 24 primary starts ran live. Timing counts grew from 2,623 wins and 72 faults to 3,082 and 96. Only five of 483 attempts used the slow motion. Carry reproduced the locked movements throughout. At first divergence from cold it paid once where both paid, failed once where both failed and failed once where cold succeeded. The latter was the choice after 85 at index 0. No acceleration in play. The earlier motor with exactly the same initial timing won one extra first divergence across twelve changed games. Keep TT788. Neither the large score difference on the first start nor the reversal since TT806 establishes a population effect.

TT478 physically replied to 458 of 459 legal arm returns. Resampling whole streaks gave a 95% interval of 99.18%–100%. Each opponent miss retained the score. All serves were unpaid. All 24 final outcomes were arm failures. There were 483 distinct receive-line position and speed combinations, only six beyond 30 cm laterally at y = −1.10 m. [Strike coverage](../tt815_actual_workspace/README.md) exposes the limited height range. The primary consumed 489 CPU seconds, 1,678 across all arms including control reuse checks. Controls only borrowed verified identical play. The earlier [verified 148](../tt786_fresh_clock/README.md) remains separate.

[Native and paired audit](summary.json) · [One-sided feedback](../tt812_timing_credit/README.md) · [Independent comparator replay](VERIFIED.md)
