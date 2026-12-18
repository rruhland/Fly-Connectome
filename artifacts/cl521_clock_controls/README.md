# CL521 · Apply the same exposure correction to the assisted motor

[Plan](PROTOCOL.md) · [Native runs](../../scripts/continual/clock_controls.py) · [Audit](../../scripts/continual/clock_controls_score.py) · [Evidence](results.json) · [Tests](../../tests/test_rebound_authority.py)

Use the [CL494](../cl494_deferred_read/README.md) nominal center and combined change. Also repeat the two [CL505](../cl505_scatter/README.md) handle-side releases. All four active arms use the [CL516](../cl516_exposure_clock/README.md) exposure clock. Assisted uses the older controller with an explicit lateral and height request. The reciprocal motor omits both but retains an assumed flight model, return response, level plane and starting configuration. The two motors differ beyond targeting. This comparison cannot attribute the entire difference to that ingredient. The cold ablation resets only the inverse. The explicit release overrides any underlying case template.

| Consecutive flights | Center | Combined change | High handle | Shifted handle |
|---|---:|---:|---:|---:|
| Table then online | 9 | 13 | 0 | 0 |
| Table frozen | 13 | 10 | 0 | 0 |
| Cold inverse | 8 | 4 | 0 | 0 |
| Assisted | 2 | 2 | 0 | 0 |
| Hold | 3 | 3 | 0 | 0 |

Every handle-facing start collided with the handle before the first blade contact. The two other starts passed the active test with pre-contact motion at tick 10. The first updating vs frozen divergence came after the first contact at ticks 84 and 54. The continuing benefit seen in [CL517](../cl517_clock_transfer/README.md) failed to replicate. Keep the table inverse and exposure clock for comparison. Neither warm variant dominates. All 20 runs ended before the six-second cap. Online peaks over 50 ms were 12.6 and 28.9 degrees per second in the two central trials. All rendered simulation ticks missed the real-time deadline. Keep the physical attachment, deadline, registration and stopping checks open.

Use CL505 settings and private profile. Run `python -m scripts.continual.native_batch clock_controls 0 1 2 3` then `python -m scripts.continual.clock_controls_score`. Primary, 210.54 worker CPU seconds in 77.58 seconds elapsed.
