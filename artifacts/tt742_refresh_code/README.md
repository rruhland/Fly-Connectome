# Refresh the compact movement as new images arrive

**Updating improved the first-cue forecast substantially, but it spoiled eight ordinary successes.** Stop changing refresh timing under this readout. The full practice gate allowed five losses. Every controller used the same 349 TT712 practice approaches and TT670 model.

| Prediction schedule | Legal | Gains | Losses | Opening returns / 24 | On TT738's 44 |
|---|---:|---:|---:|---:|---:|
| Ordinary TT708 approach and drive | 320 | 0 | 0 | 19 | 22 |
| Compressed at first cue | 303 | 11 | 28 | 20 | 26 |
| Compressed at 0, 5, 10 | 329 | 15 | 6 | 23 | 31 |
| Compressed at every tick through +10 | 330 | 18 | 8 | 22 | 30 |
| Dense every tick through +10 | 327 | 16 | 9 | 23 | 31 |
| Refreshed compressed approach and TT655 finish | 329 | 18 | 9 | 22 | 30 |

The 960 TT476 successes supply an optical reading at each of the first eleven ticks. For each new sight find nearest examples at the same clock and fit their movement coefficients by local affine regression. Decode the new movement and use its current command with actual encoder feedback. At +10 commit to the remaining drive, retaining encoder feedback. All forecasts only use images up through the issue clock. Rehearsal uses previously recorded optical readings, so a new movement could change later readings in physical play.

On the selected TT738 subset the refresh meets the count and loss criteria in isolation. That subset omits every earlier successful follow-up. On the complete panel just 10 of the 18 modeled rescues were also native baseline misses. Six of eight modeled regressions were native baseline successes. This trial re-simulates the approach. The TT736 baseline instead starts with the observed posture at +10. Fitting took 4.0 CPU seconds, preparing predictions 2.1 and nominal grading 91.3. [TT743](../tt743_tolerated_movement/README.md) uses the paired native lessons for a separate online learning test.

[Protocol](protocol.json) · [Fit](fit.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt742_refresh_code.py)

```bash
python -m scripts.experimental.tt742_refresh_code fit
python -m scripts.experimental.tt742_refresh_code run
```
