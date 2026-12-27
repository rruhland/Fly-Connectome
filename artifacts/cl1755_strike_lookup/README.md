# CL1755 · Recall improved fast-motion prediction and lost four openings

**Matching the slow Ready response to earlier fast strikes reduced early prediction error by 14% across 156 active offers. Four previously successful openings were displaced, with none recovered.** Leave the action policy unchanged.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/strike_lookup.py) · [Results](results.json.gz) · [Tests](../../tests/test_strike_lookup.py) · [Hashes](files.sha256) · [Projection test](../cl1756_strike_projection/README.md)

Start each attempt from the table model conditioned on its own Ready receipts. For each joint use the predicted cumulative response to a unit step as an eight-dimensional key. Store a small regression for the error in the first five increments of the actual strike. Retrieve the corrections from up to 128 past openings using Gaussian similarity to the new key. Learn after scoring, even on a lost offer. No setup identifier, simulated state or power label. The memory sees the original player's movements. Each comparison then simulates its own responding arm and direct rates using the same recorded camera stream. Cross-attempt learning from one's own altered behavior still needs testing.

Use 120 original films from [CL1745](../cl1745_ready_credit/README.md), 24 remounts and 16 new starts from [CL1754](../cl1754_observer_margin/README.md), in archive order. Verify each original continuous history first, including every command and encoder. The reset control uses fresh table conditioning on every attempt. All comparisons keep within-movement encoder learning. Four unstarted offers remain in scoring. Reproduce every reset movement in CL1745.

| Memory | Initial error, counts | Powers 45 / 50 mm | Timing minima 45 / 50 | Openings | Measured / issued rapid turns |
|---|---:|---:|---:|---:|---:|
| Reset | .838 | 198 / 181 | 171 / 166 | 141 | 87 / 96 |
| Last movement | .755 | 194 / 182 | 168 / 163 | 138 | 94 / 97 |
| Uniform | .762 | 193 / 179 | 166 / 163 | 137 | 95 / 95 |
| Local | .722 | 194 / 179 | 167 / 162 | 137 | 96 / 96 |
| Reversed | 1.204 | 195 / 179 | 172 / 165 | 140 | 94 / 96 |

On first attempts local recall earned 48 vs 47 powers, losing an opening. Later it earned 146 vs 151. Across the 24 changes and restorations, 22 offered usable first readings. Error fell from .769 to .735, improving over uniform .746 and previous .864. All had at least 23 powers and local tied reset at 23. On the 16 new arms it was 1.020 vs 1.019 reset, with a restored third lift on 175082. Most predictive improvement came from the three older panels. Peak simulated travel after expiry was 3.89° for both local and reset. Analysis used 8.84 CPU s.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.strike_lookup
.venv/bin/python -m pytest -q tests/test_strike_lookup.py
```
