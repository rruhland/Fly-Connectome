# Can the arm wait and use a later sighting on slow incoming shots?

**Stop the delayed finish.** In the historical TT754 reset stream, 11 of 493 approaches had more than 8.5 projected ticks to the receive line at cue +10. Eight of those 11 failed. Three were still descending when measured and none could be rescued by any variant here. This is an exploratory subgroup selected after seeing the outcomes.

| Native intervention | Legal / 11 | Rescued | Spoiled |
|---|---:|---:|---:|
| Original TT754 reset | 3 | 0 | 0 |
| Wait and project the earlier sighting | 5 | 2 | 0 |
| Same wait and use the later archived reading | 6 | 3 | 0 |
| Wait for the typical remaining flight time and use that reading | 5 | 2 | 0 |

Keep the actual public history, commands and prior learning through cue +10. The first two alternatives hold for [TT732](../tt732_stroke_clock/README.md)'s delay, up to six controls. The last holds until the estimated remaining flight reaches 6.04 ticks plus a half tick of tolerance, with an eight-tick limit. The 6.04 figure is the median of 960 earlier successful TT476 teacher examples. Recompute TT754's late movement from the specified optical input and the current measured body, applying its signed correction and the same learned threshold as before the current award.

Every variant ran in native physics on the same incoming ball. All 44 short reissues reproduced the duration, events and legal award. During the wait, later ball measurements came from the historical camera stream. The changed posture might alter visibility during live play. The trial used 154.1 worker CPU seconds. None of the approaches met the five-rescue threshold.

[Protocol](protocol.json) · [Scores](summary.json) · [Implementation](../../scripts/experimental/tt755_slow_sight.py)

```bash
m=scripts.experimental.tt755_slow_sight
for i in 0 1; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
