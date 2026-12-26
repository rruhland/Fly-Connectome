# CL1573 · Memory when every learner can act from shot one

[Protocol and references](PROTOCOL.md) · [Code](../../scripts/continual/packet_tracking.py) · [Results](results.json) · [Tests](../../tests/test_packet_tracking.py)

**Carrying observations from an empty start helped on the original 48 short histories and tied resetting on the next 25.** With the same immediate availability it preserved two rolling wins that resetting lost, gained one and gave up one nominal award. It still tied a simple unit check on nominal scores. Updating a practiced learner changed one choice and no awards. No replicated online advantage.

The [CL1569](../cl1569_optical_practice/README.md) rank-based rule can only act after nine prior measurements. Initialize a new rule with width one in the same units of 30 mm, 30 mm and 10 ms. After each usable later optical measurement, multiply width by exp(.09) if the pre-update error exceeded it, otherwise exp(−.01). Update the prediction by the original recursive linear fit. Use only prior information when selecting each action. The simple unit rule keeps the original untrained forecast and width one. Width and forecast controls each update only one quantity from an empty start. Practice is 93 earlier CL486 examples and ended at width 1.310.

Compare the original rolling action to the existing raw four-read response on the [CL1565](../cl1565_optical_uncertainty/README.md) fixed historical approaches. Each condition keeps the original gain updates. Only the extra optical check changes. Eligible counts include decisions retaining rolling. Stable requires the native award at nominal height and both ±1 mm changes. The groups have different histories but reuse previously inspected results.

| Extra check | Eligible | Switched | Nominal / stable | Transfer eligible | Switched | Nominal / stable |
|---|---:|---:|---:|---:|---:|---:|
| Rolling | 48 | 0 | 30 / 28 | 25 | 0 | 16 / 16 |
| Always raw | 48 | 48 | 34 / 32 | 25 | 25 | 21 / 21 |
| Rank reset | 4 | 0 | 30 / 28 | 4 | 1 | 17 / 17 |
| Rank carry | 46 | 4 | 31 / 29 | 24 | 5 | 20 / 20 |
| Unit | 48 | 22 | 34 / 32 | 25 | 13 | 21 / 21 |
| Immediate reset | 48 | 20 | 32 / 30 | 25 | 12 | 21 / 21 |
| Immediate carry | 48 | 10 | 34 / 33 | 25 | 6 | 21 / 21 |
| Width only | 48 | 8 | 33 / 31 | 25 | 8 | 20 / 20 |
| Forecast only | 48 | 21 | 35 / 33 | 25 | 9 | 21 / 21 |
| Practice frozen | 48 | 11 | 34 / 33 | 25 | 7 | 21 / 21 |
| Practice updating | 48 | 12 | 34 / 33 | 25 | 7 | 21 / 21 |

Carry and reset disagreed on 12 initial decisions. Carry preserved rolling wins on 7758 and 5697, saved 12364, and missed the reset-only nominal rescue on 2984. The net difference was +2 nominal and +3 stable. All six disagreements on transfer left the awards unchanged. The unit rule lost 7758, while forecast-only preserved it and retained the same five nominal gains. Its extra nominal win relative to carry was 2984. These first-switch counts and pairwise differences are in the results. No selection based on these scores, no new game and no estimate of changed opponent behavior.

Run `python -m scripts.continual.packet_tracking` in the CL1565 environment with output absent. Recorded CPU 2.57 seconds.
