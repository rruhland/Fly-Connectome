# CL1305 · Carrying measured camera delay helps prediction after the switch, yet costs returns

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/lens_memory.py) · [Independent replay](../../scripts/continual/lens_memory_score.py) · [Results](results.json)

**Both players made 21 powered returns in 32 simulated releases.** The lens memory produced a second powered hit on 129603 and a new single hit on 129604. Both gains were in the first room. It lost singles on 129620 and 129635 in two other rooms. This rules out promotion under the protocol. Preserve the [short-flight player](../cl1296_sliding_switch/README.md) and retire this clock adjustment as a route to more returns.

The external camera now sees an approximation of the wrist camera assembly during preparation and play. Compared with [CL1303](../cl1303_bracket_clock/README.md) the sizes, positions and brightness changed. The camera mounts, lighting and backgrounds remain synthetic. The four side delays in ms changed from 36 to 72, 70 to 39, 42 to 74 and 67 to 32 on the second attempt, returning on the sixth. These shifts approximate a buffered frame. They are hypotheses for testing, with no measurements of these exact shifts on hardware. We reused the CL1296 development drops. Two matched conditions independently acquired their optical rebound memory and used the same startup timing estimate. Only the new condition carried a delay fit from a previous usable swing. Both use public observations. There was no extra gesture, teacher or hardware input.

| Mean absolute error in side delay, ms | Drops | Startup retained | Lens memory |
|---|---:|---:|---:|
| First | 4 | 4.25 | 4.25 |
| First after a change | 8 | 18.25 | 34.00 |
| Other later drops | 20 | 21.05 | 2.60 |
| All | 32 | 18.25 | 10.66 |

On 30 active drops, the retrospective measurement missed by .90 ms on average. The lens detector found a point on all 1,419 images, an optimistic visibility assumption. Even a highly accurate measurement of the last delay can give a poor estimate of the next delay. On 129633 the camera reverted without an activation. The stale estimate persisted through 129634. The effect of learning depends on how long a setup stays unchanged.

| Play | Startup retained | Lens memory |
|---|---:|---:|
| Drops with a powered second contact | 19 | 18 |
| Consecutive powered pairs | 2 | 3 |
| Three consecutive powered returns | 0 | 0 |
| Powered returns by room | 5, 7, 6, 3 | 7, 7, 5, 2 |
| Missed activations | 2 | 2 |

Count returns after the initial contact, requiring upward paddle speed above 50 mm/s and rise of at least 45 mm. An initial passive rebound earns nothing. Both arms missed 129628 and 129633. This development test says little about real lens visibility, the actual source of overshoot, or a new user's first attempt.

Both held controls per setup stayed inactive. No sustained warnings. Over 22.9 matched seconds rapid reversals fell from 2.53 to 2.23 per second and median jerk per speed rose from 620 to 635/s². Reissuing the motor records and re-rendering the side frames reproduced the saved detections and timings. An independent check revealed a gap in the portable CL1300 reader at larger delays. It reproduced only 95 of 108 full-weight pitch receipts with the new player's selected delay.

Run `python -m scripts.continual.native_batch lens_memory 0 1 2 3` followed by `python -m scripts.continual.lens_memory_score`. Generation 372.30 CPU s and verification 223.52.
