# CL1764 · Carrying a fraction of a servo count

**Less rounding error did not produce more lifts.** Carrying only the fractional revision due to new evidence cut the tracking error in half. It still displaced an opening and issued more rapid reversals.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/rate_residue.py) · [Rounding](../../scripts/continual/rate_residue.hpp) · [Results](results.json.gz) · [Tests](../../tests/test_rate_residue.py) · [Hashes](files.sha256)

Take the [CL1760](../cl1760_strike_revision/README.md) camera histories and paired initial estimates. Evaluate the continuous rate twice from the same current state, with the starting and updated estimates. Clip both to the available range. Starting with the ordinary rounded command for the entry estimate, round the difference separately. Optionally include the previous unspent fractional difference and store the new one, discarding excess beyond the permitted rate. The whole-rate control instead carries error on the entire live command. No change to permission, travel limits or velocity ramp. Compile a temporary variant of the driver and reconstruct every increment separately in Python. Baseline and held commands and both grades across all shifts matched.

Mean absolute accumulated discrepancy measures how closely the sequence of incremental changes above the rounded entry rate tracks the desired continuous change, in counts on each actor's visited states. Average across axes and time then across active offers. This is about the contribution of learning. It does not measure physical position accuracy.

| Reset | Error | Lifts 45 / 50 mm | Minima | Lost openings | Rapid pitch turns issued / measured |
|---|---:|---:|---:|---:|---:|
| Active | .561 | 198 / 181 | 171 / 166 | 0 | 96 / 87 |
| Held | — | 195 / 179 | 165 / 162 | 2 | 89 / 101 |
| Separate | .427 | 198 / 181 | 172 / 167 | 0 | 97 / 90 |
| Fraction of change | .280 | 198 / 182 | 172 / 167 | 1 | 108 / 90 |
| Whole rate | .585 | 198 / 181 | 169 / 163 | 1 | 93 / 89 |

Use CL1760 scoring on all 160. Peak post-expiry pitch travel went from 3.89° to 3.83° with the carried fraction. With local memory it earned 196 / 182 vs 194 / 179 active and 197 / 183 held. Measured turns were 99 vs 96 and 89.

On [CL1758](../cl1758_shape_trial/README.md)'s 175806, holding the starting estimate earned two lifts. Separate and carried changes first differed from active two reads after activation, whole-rate carry seven reads after activation. All three still scored zero across all timing shifts. On the other 11 recorded offers all five variants earned 15. Fixed visual evidence throughout. Stop here. 9.67 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.rate_residue
.venv/bin/python -m pytest -q tests/test_rate_residue.py
```
