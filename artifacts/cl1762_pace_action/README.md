# CL1762 · Does a better arrival estimate improve joint control?

**Reject the direct timing change.** [CL1761](../cl1761_exposure_pace/README.md)'s fitted clock reduced arrival error by 20% on recorded drops. Driving the joints on the corrected time cost one power with more rapid reversals.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/pace_action.py) · [Results](results.json.gz) · [Tests](../../tests/test_pace_action.py) · [Hashes](files.sha256)

Add the estimated difference in remaining time to the direct rate and its late adjustment starting on the first public flight revision. Preserve timing gates, material estimate, braking, permission and expiry. Reissue the same 160 optical histories with arm measurements responding to actual issued commands. Each player starts either with a table prior conditioned on the original Ready evidence for that attempt or the table prior carried across the setup with its own encoder evidence. Held variants accumulate measurements while keeping the current readout fixed for that attempt. Original reset and held matched [CL1756](../cl1756_strike_projection/README.md), original carry matched the recorded commands.

| Feedback | Time | Powers 45 / 50 mm | Minima | Openings lost | Measured pitch turns |
|---|---|---:|---:|---:|---:|
| Ready | Original | 198 / 181 | 171 / 166 | 0 | 87 |
| Ready | Fitted | 197 / 180 | 171 / 166 | 0 | 102 |
| Ready | Fixed | 197 / 180 | 171 / 166 | 0 | 104 |
| Ready | Reversed | 192 / 176 | 171 / 164 | 1 | 89 |
| Carried | Original | 198 / 187 | 174 / 169 | 0 | 90 |
| Carried | Fitted | 193 / 181 | 171 / 163 | 3 | 104 |
| Carried | Fixed | 195 / 183 | 171 / 163 | 2 | 105 |
| Carried | Reversed | 191 / 180 | 174 / 167 | 2 | 91 |

Use [CL1760 scoring](../cl1760_strike_revision/README.md). Ready fitted gained two powers, lost three and raised peak observed post-expiry travel from 3.89° to 3.94°. On the latest 40 it improved minima 37 / 37 → 40 / 40 but powers fell 46 / 44 → 45 / 43. On first offers 47 / 44 → 46 / 43. Holding the arm estimate also cost one at 45 mm with Ready and six with carry. The same recorded camera history after a changed command is a limitation. Stop the correction here. 12.88 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.pace_action
.venv/bin/python -m pytest -q tests/test_pace_action.py
```
