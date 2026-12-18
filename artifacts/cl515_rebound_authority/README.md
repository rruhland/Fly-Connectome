# CL515 · How much can a motor change after a visible rebound?

[Plan](PROTOCOL.md) · [Movement library](../../scripts/continual/rebound_authority.py) · [Audit](../../scripts/continual/rebound_authority_score.py) · [Evidence](results.json) · [Tests](../../tests/test_rebound_authority.py)

Use all [CL510](../cl510_rolling_cuts/README.md) development opportunities. The older [TT2230](../../scripts/experimental/tt2230_postbounce_authority.py) single-axis pulses with privileged timing recovered only 14 of 65 displaced wins at reversal. [CL257](../cl257_midflight/README.md) updated an entire trajectory and lost ten wins for three saves. Here we learn which joint changes tend to occur together. Align 32 nearby demonstration tapes in time, compute four principal directions of cumulative command variation and orient each toward a fresh forecast. Apply a half or full standard deviation in either direction. Compare a full retrieval change and its reverse. Retain the prefix and reconcile the accumulated difference over up to four writes. Apply at the second rising inbound packet following a fall or six cycles later. Test each movement with the same control at all three heights. The delayed arm gets the same proposals as the early arm.

The public trigger fired on all 93 offers and left 4–20.75 ticks to contact on the 88 original hits, median 12.56 ticks (209 ms). Two detections preceded actual bounce, 14892 leg 3 and 6273 leg 0. The initial audit assumed all triggers would follow the bounce. We retained both early detections in every count and recorded the mismatch. Relative to a later public estimate, median absolute lateral and timing errors fell from 8.83 to 2.94 mm and 4.32 to 1.07 ms. Height error increased from 15.99 to 18.33 mm.

| At 93 matched decisions | Legal | Stable | Saved | Lost |
|---|---:|---:|---:|---:|
| Prior CL486 | 69 | 64 | 0 | 0 |
| Full change | 60 | 55 | 3 | 12 |
| Full reversed | 55 | 43 | 2 | 16 |
| Best single early change in hindsight, fourth mode at +0.5 | 72 | 65 | 5 | 2 |

Some early action could win 13 of 24 failures, five also under both shifts, including a nominal save on one original miss (4491). Delaying 100 ms reduced this to 12 and four, with zero complete misses saved. The highest save count from a single change was five at either delay. The early library passed the criterion to [test a readout](../cl518_rebound_choice/README.md). No change to game scores or online player.

Use CL510 settings. Run `python -m scripts.continual.native_batch rebound_authority 0 1 2 3` then `python -m scripts.continual.rebound_authority_score`. Primary, 6,523 branches, 155.15 worker CPU seconds and 95.48 seconds elapsed.
