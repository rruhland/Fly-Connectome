# CL1402 · The arm forecast improved even when a strike was lost

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/strike_forecast_error.py) · [Results](results.json)

From CL1399 exported Ready histories, hold the learned eight-tap response fixed during an attempt. Update from actual issued commands and measured pitch after it. Compare against the frozen table response on those exact same exchanges. Average errors within each attempt before averaging across attempts. Skip the first active recording in each room in the table below. Both forecasts start identically. Joint errors are in degrees per pitch joint per exchange.

| Later attempts | Entire attempt | Opening five | Near second impact | Near third impact |
|---|---:|---:|---:|---:|
| Repeat, learned / table | .0273 / .0636 | .0502 / .1157 | .0582 / .1770 | .0583 / .1194 |
| Fresh, learned / table | .0267 / .0583 | .0509 / .1017 | .0694 / .2018 | .0458 / .1323 |

All 54 later attempts improved overall and at opening. Around second contact, 53/53 improved. At third contact 43/44 improved. For 139116 and 139122 the mean absolute errors in vertical motion from the fixed joint tangent near second contact fell from 2.73 to .64 mm and 3.11 to 1.39 mm. The table profile nevertheless won both in the paired [CL1401](../cl1401_profile_swap/README.md) replay. Accuracy is measured on the original actions only. The pitch motor uses the sum of three response taps per joint and does not directly optimize success from the predicted motion. Preserve adaptation and test action changes.

Run `python -m scripts.continual.strike_forecast_error`. CPU 1.19 s.
