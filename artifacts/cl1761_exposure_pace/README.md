# CL1761 · Arrival of the ball and arrival of the images

**Smoothing the frame times helped forecast the second physical contact.** A fixed 30 Hz estimate did slightly better than learning the cadence. The later camera observation went the other way. Test whether this affects actions in [CL1762](../cl1762_pace_action/README.md).

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/exposure_pace.py) · [Results](results.json.gz) · [Tests](../../tests/test_exposure_pace.py) · [Hashes](files.sha256)

Take the [160 original attempts](../cl1760_strike_revision/README.md). Infer each sample's ordinal since first receipt by rounding inter-stamp gaps against the previous estimate. Regress observed time on ordinal with a 12-interval baseline at nominal cadence as prior. Center the last 13 readings, retaining the ordinal gaps. At the first revised flight the actor can refit its rising arc on this clock. Compare the change in predicted time using the same observations and assumed exposure age. No launch, physical clock, setup identity or later evidence in the estimate.

The audit reproduced the original predicted time within 10 ns on all 152 revisions. The original controller uses 40 ms age on these films. A preliminary reconstruction using the older 33⅓ ms default missed that match by 6⅔ ms. Correcting the common age leaves differences between the competing fits unchanged. The actor cannot infer exposure delay from delivery spacing alone.

| Absolute error in ms | Original | Fitted | Fixed | Last stamp shift only | Rest of fitted effect | Reversed |
|---|---:|---:|---:|---:|---:|---:|
| Later contact, 150 | 14.90 | 11.93 | 11.84 | 14.66 | 12.58 | 19.38 |
| Last 88, 83 scored | 14.25 | 12.19 | 12.08 | 13.97 | 12.76 | 18.33 |
| Last 40, 38 scored | 12.84 | 11.73 | 11.64 | 13.10 | 11.94 | 16.97 |
| Later optical estimate, 151 | 16.15 | 17.42 | 17.35 | 16.82 | 16.80 | 16.24 |

The fitted estimate beat original on 98 contacts and lost 52. Its average signed error went from −5.76 to −6.88 ms. The absolute advantage over original survived omitting any one panel. CL1750 alone worsened 12.86 → 13.07 ms. The second target extrapolates the first subsequent clearly descending sample to a 26 mm reference. A time at a fixed height on the original clock can be different from the time the moving blade meets the ball. Neither result establishes actual camera accuracy. The newest panels are reused development data. 2.81 CPU seconds plus 3.02 for the initial reconstruction.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.exposure_pace
.venv/bin/python -m pytest -q tests/test_exposure_pace.py
```
