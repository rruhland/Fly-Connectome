# CL818 · Learning the departure improved timing on 19 of 21 flights

[Protocol](PROTOCOL.md) · [Clock](../../scripts/continual/departure_clock.cjs) · [Generation](../../scripts/continual/departure_clock.py) · [Audit](../../scripts/continual/departure_clock_score.py) · [Results](results.json) · [Independent reconstruction](../../tests/test_departure_clock.py)

**The visual lesson improved early forecasts and bought two active pairs. Neither continued through the fourth hit.** Stop this change under the registered criteria. Keep the estimate for comparison. This was a development panel selected for follow-up after [CL814](../cl814_second_drop/README.md) and [CL815](../cl815_third_speed/README.md).

Learn an eight-tap blade displacement residual from the previous drop using the [CL743](../cl743_face_response/README.md) zero-centered ridge fit. At each provisional arrival estimate, two completed encoder intervals around the public departure estimate give a central speed through the learned filter. Adjust the deadline by twice the speed difference times one plus the current rebound ratio, divided by the gravity estimate from CL666. Retain the original time if already past or beyond the original 14-read window. Leave optical confirmations and the original speed and pitch rules in place. There is no true impact flag. The time change affects the requested joint movements.

For the forecast columns, compare with the time of the third collision on the **original** trajectory. All proposals start from identical observed motion. Median available lead was 245 ms. Of 24 drops, two lacked a third collision and one lacked a comparable forecast. The other columns count closed-loop outcomes on all 24. Checks reproduced the first two contacts before the correction, with later rise allowed to change.

| Clock | Mean absolute error, ms | Improved / 21 | Pairs | Through fourth | Active / in band | End near Ready | Median post-expiry travel, ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL814 carry | 25.37 | — | 10 | 3 | 38 / 8 | 8 | 1.35 |
| Learned departure | 15.78 | 19 | 12 | 3 | 40 / 6 | 9 | 1.42 |
| Mean table | 26.32 | 9 | 10 | 3 | 38 / 8 | 9 | 1.28 |
| Rotate learned taps by four | 36.23 | 4 | 10 | 3 | 38 / 6 | 8 | 1.53 |
| One read early | 32.33 | 8 | 10 | 4 | 37 / 4 | 10 | 1.37 |

The learned correction advanced 13 of 21 forecasts. It gained pairs on 81407 and 81421 in different histories, with no displaced pair. Removing either leaves one gain. Both failed on the fourth. Worst post-expiry travel was 2.49° on 81406. Median jerk per speed changed from 697 to 672 s⁻² and reversals per moving second from 15.88 to 15.33. [CL820](../cl820_motion_tail/README.md) challenges that motion directly. All variants kept 22 active seconds, missed 81422 and had no early activations or action in four held waits. Every arm had one open flight at the two-second cutoff. These experiments used a supervised return and an already acquired local reference.

Use the CL814 environment. Initial generation and scoring used 373.59 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.departure_clock
python -m scripts.continual.departure_clock_score
python -m pytest -q tests/test_departure_clock.py
```
