# CL953 · Tool flexibility changed the cost of adaptation, mostly on one drop

[Protocol](PROTOCOL.md) · [Trial](../../scripts/continual/flex_switch.py) · [Paired replay](../../scripts/continual/flex_switch_score.py) · [Results](results.json)

For every CL952 release, switch only the modeled blade, mount and pitch flexibility together. Compare an updating varied pitch estimate with the same estimate frozen. CL952 combined the flexible blade with an alternate joint assignment and a different camera regime. The following counts combine original and switched runs. Each column pair uses the same four releases on both tools.

| Joint and camera group | Rigid online / frozen | Flexible online / frozen | Change in online advantage |
|---|---:|---:|---:|
| Original | 29 / 12 | 23 / 10 | +4 |
| Alternate | 22 / 35 | 16 / 42 | +13 |

Rigid favored updating by 17 more active strikes than flexible. That difference stayed positive on removing each room (+14, +5, +16, +16). But 13 came from 86406. On 86410 the online player lost twelve to frozen on both tools. Simply identifying a flexible blade would not tell this learner when to adapt. See [CL955](../cl955_drive_cross/README.md) for a separate motor intervention.

On the eight newly switched drops online and frozen tied at 45 active. Online had 23 near target and four active through fourth, frozen three and three. Both missed one release, made five active pairs, had one open run at eight seconds and stayed still on all four waits. Online vs frozen error forecasting joint changes from the same public commands averaged .061° vs .142° per activated start. Reversals per moving second were 15.00 vs 16.36 and jerk per speed 675 vs 671. Generic online got 36 active and permuted online got 34. All new command streams, calibration prefixes, observations, posterior updates and simulated contacts replayed.

Eight familiar simulated drops under assisted preparation, calibration held at the original estimate. No physical trials. Generation and verification used 342.75 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.native_batch flex_switch 0 1 2 3
python -m scripts.continual.flex_switch_score
```
