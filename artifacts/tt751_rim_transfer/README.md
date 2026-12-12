# Does the signed response transfer to an earlier movement?

**Three real faults repaired, including two opening failures, with all 14 wins preserved.** The transfer gate required four net. The explanation that measuring the contact point hides substantially more motion of the ball center also missed its test.

Freeze the [TT750](../tt750_signed_height/README.md) rule. Apply it to every flagged TT710 approach. These games used TT553 preparation and the TT655 drive, with a different set of historical assignments from TT747. Check the unchanged awards, contacts and legal landings against the originals, then reissue all 75 short native trials from saved state. There was no online gain adjustment.

| Policy | Legal / 25 | Opening wins / 5 | Ball center lift | Contact point lift |
|---|---:|---:|---:|---:|
| Original drive | 14 | 1 | — | — |
| Aim down | 17 | 3 | +2.45 mm | +2.06 mm |
| Aim up | 8 | 0 | −6.58 mm | −2.47 mm |

Lift is the median paired change in world height relative to the racket center at first contact. There were 23 common contacts for each sign. All three repairs had positive changes in ball height, from 4.07 to 9.67 mm. The median over all paired shots remained below 5 mm and less than 3 mm above contact-point lift. Native trials cost 187.8 CPU seconds.

Across TT750 and TT751 all 51 corrections reached their maximum drive change in at least one component. [TT752](../tt752_bounded_response/README.md) tests how much motion survived the shared scaling, separately from the quality of the arm response model.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt751_rim_transfer.py)

```bash
m=scripts.experimental.tt751_rim_transfer
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
