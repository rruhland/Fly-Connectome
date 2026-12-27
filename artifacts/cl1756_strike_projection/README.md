# CL1756 · A correction can affect action only after feedback

**The part of the correction that the motor cannot initially read changed 151 of 160 command histories once the observer learned during play.** Freezing just this update left every one of those starting differences invisible throughout. Neither projection passed the play test.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/strike_projection.py) · [Results](results.json.gz) · [Tests](../../tests/test_strike_projection.py) · [Hashes](files.sha256)

Use [CL1755](../cl1755_strike_lookup/README.md)'s 160 offers. The [observer](../../scripts/continual/stopping_play.cjs) gives the motor one sum per pitch joint over the first three of eight impulse coefficients. Split the learned change into a vector with equal contributions along those three entries and the remainder, whose sum there is zero. Keep all camera evidence and the observed training stream unchanged. Active and frozen refer only to the adjustment from the current strike. Every controller still uses the learned direct rate policy with live arm motion in the mechanical replay. Own images after changed commands remain untested.

| Updates and lesson | Initial error, counts | Powers 45 / 50 mm | Timing minima | Openings | Displaced | Measured rapid turns |
|---|---:|---:|---:|---:|---:|---:|
| Active reset | .838 | 198 / 181 | 171 / 166 | 141 | 0 | 87 |
| Active full | .722 | 194 / 179 | 167 / 162 | 137 | 4 | 96 |
| Active visible part | .870 | 194 / 181 | 167 / 164 | 139 | 3 | 90 |
| Active remainder | .791 | 197 / 181 | 169 / 166 | 141 | 1 | 88 |
| Frozen reset or remainder | .838 / .791 | 195 / 179 | 165 / 162 | 140 | 0 | 101 |
| Frozen full or visible part | .722 / .870 | 197 / 183 | 169 / 165 | 140 | 3 | 89 |

With the estimate frozen, commands and phase scores matched exactly within each pair despite their different forecasting errors. Active feedback can mix components of the estimate, so a difference in initially unread coefficients matters from a later receipt onward. Both components together lost the opening and repeat on 172624, while each alone kept both. With the direct component alone 174912 regained a pair. On 169310 only the remainder recovered the opening.

The effect of adding memory switched from +2 powers frozen to −4 active. In the last 88 offers, frozen full vs frozen reset earned 110 vs 106 with two more openings and none lost. Active full vs active reset tied at 107 with one opening lost. On the latest 40 offers, all four active variants earned the same 37 / 37 timing minima. Do not freeze learning on this evidence. Test how to keep accumulating data without turning every revision into a motion change during a sensitive strike, and check displaced openings as well as repeat counts. Analysis used 22.01 CPU s.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.strike_projection
.venv/bin/python -m pytest -q tests/test_strike_projection.py
```
