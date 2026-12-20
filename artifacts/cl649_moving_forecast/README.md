# CL649 · A promising early correction had uneven effects

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/moving_forecast.py) · [Verification](../../scripts/continual/moving_forecast_score.py) · [Results](results.json) · [Tests](../../tests/test_moving_forecast.py) · [Fresh test](../cl651_fresh_motion/README.md)

The independent approach_design review identified six lost wins among seven short histories on CL640. Give the CL641 arm a new estimate of future effects after two and four more camera ticks, or after four only. Revise positions, velocities and timing from each new discrepancy with the initial forecast. Keep the issued commands, body state, ongoing motor updates and chosen side. Use the earlier CL424 reliability weighting on approaches with four or fewer initial inbound observations. The learned variant fits two optical gains online against later observed crossings, including on long approaches. There is still an assisted optical forecast, a learned table effect library, direction selection and ready recovery.

| Player | First eight CL624 starts | Total | Median | Zeros | Approaches revised |
|---|---|---:|---:|---:|---:|
| CL641 carry | 2 2 4 1 1 2 6 2 | 20 | 2 | 0 | 0 |
| Single | 5 2 5 2 0 2 4 3 | 23 | 2.5 | 1 | 6 |
| Twice | 12 2 8 8 3 4 2 1 | 40 | 3.5 | 0 | 7 |
| Learned gain | 3 1 3 1 3 4 3 1 | 19 | 3 | 0 | 3 |
| Twice, frozen arm | 2 1 3 4 3 3 4 1 | 21 | 3 | 0 | 3 |
| CL641 frozen | 2 1 3 4 3 3 4 1 | 21 | 3 | 0 | 0 |

Twice gained 21 in the first half and lost one in the second, missing the consistency rule. It gained ten after removing its best start. Fitting gains from 27 later observations lost 21 vs twice. No delay or gain tuning. The independent replication was registered while the pilot was running. The opponent replied to 39 of 40 legal returns for twice, 30 changed multiple dimensions and 19 did so repeatedly. Twice policy p99 was 2.14 ms with one overrun. Full-loop overruns reached 832 under concurrent load.

All 32 games had public command reissue and independent native replay. Run `python -m scripts.continual.native_batch moving_forecast 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.moving_forecast_score`. Primary implementation and verification, 451.04 CPU seconds.
