# CL1164 · A shorter first flight exposes the second-lift deficit

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/short_margin.py) · [Checks](../../scripts/continual/short_margin_score.py) · [Results](results.json) · [Tests](../../tests/test_short_margin.py)

Four new development installations. Eight drops per setup, four unannounced rebound levels in balanced order, two heights per level (218 and 258 mm above the nominal origin), continuous arm and memory, and one held descent. Racket flex, grip, release bias and the two camera positions and delays vary between installations. Side exposure ages are 32, 53, 44 and 38 ms. Wrist target ages are 52, 35, 59 and 41 ms with jitter. No installation or ball identifiers enter the learner. The controller estimates grip and body response and uses a pooled optical prior from earlier bouncing experience. Compare continued motor learning (wide) with freezing after the first preparation (startup). Grip learning continues in both. No correction for previous release direction.

## How well did the challenge match the recorded arm?

| Median on visible pairs | [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) | Wide | Startup |
|---|---:|---:|---:|
| Paired lows | 8/8 activations | 24/32 releases | 25/32 releases |
| Interval, ms | 224 | 240 | 240 |
| Signed drift, ball radii | +2.41 | +1.06 | +1.21 |
| Rise, ball radii | 2.19 | 2.79 | 2.76 |
| Frame period, ms | 32 | 32 | 32 |
| Frame to read, ms | 15.3 | 19.7 | 19.7 |
| Time margin at third mark, ms | −31 | −23 | −17 |
| Positive margin at third mark | 2/8 | 6/32 | 9/32 |

Both timing criteria passed. Wide reduced the median interval from [304 ms](../cl1163_margin_gap/README.md). The same 40 ms lag assumption and 100 ms movement budget leave positive time after marks one, two and three on 23, 14 and six wide drops. Using actual simulated second contacts gives 23, 13 and five. Six of eight archived activations had a counterpart within 32 ms and one radius each in drift and rise for each player. Requiring adjacent observations drops wide coverage to five. Of 12 matching wide releases seven earned a powered lift and none a pair. Previous [CL1082](../cl1082_short_desk/README.md) also achieved short intervals but matched only two archived cases on its local player. Camera coverage remains imperfect and the fastest archived interval of 128 ms is outside the wide range of 192–336 ms. The real controller attempted a first stroke. The simulator prepares for the second, with motion during that preparation sometimes already affecting the first impact. These previously studied activations informed the challenge.

## Performance

| Rebound | Wide second contacts / 8 | Median paddle speed there, mm/s | Median resulting rise, mm | Powered seconds wide / startup | All powered hits wide / startup |
|---|---:|---:|---:|---:|---:|
| .50 | 6 | 73 | 18 | 0 / 0 | 0 / 0 |
| .57 | 7 | 103 | 35 | 1 / 1 | 1 / 1 |
| .62 | 6 | 188 | 58 | 6 / 6 | 6 / 6 |
| .77 | 5 | 218 | 113 | 5 / 6 | 7 / 7 |

Every drop started. All holds remained inactive. Both players scored 14 hits, median zero, best two, two preparation flags and worst 100 ms travel 1.12 mm. First offers earned two hits across four setups each. A powered hit requires upward speed over 50 mm/s and a rise of at least 45 mm. Wide had 23 second contacts above the speed threshold but only 12 powered seconds. It lost 116406 and had two pairs vs one. Rapid turns rose from 1.14 to 1.43/s while matched jerk per speed fell from 729 to 687. No promotion.

[CL1165](../cl1165_fast_flights/README.md) tests earlier estimates. [CL1166](../cl1166_linked_impacts/README.md) estimates what preparing early does to both impacts. [CL1167](../cl1167_mount_reserve/README.md) addresses the steepest setup with six edge losses before a second contact.

Run `python -m scripts.continual.native_batch short_margin 0 1 2 3` then `python -m scripts.continual.short_margin_score`. Requires the Desk 65 Git object. Generation 302.17 and replay 108.03 Python CPU seconds.
