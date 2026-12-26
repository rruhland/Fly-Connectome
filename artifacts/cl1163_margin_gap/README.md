# CL1163 · These simulation panels give the learner more time

[Protocol](PROTOCOL.md) · [Scoring](../../scripts/continual/margin_gap.py) · [Results](results.json)

Use the same first visible low and read timestamps as [CL1162](../cl1162_camera_margin/README.md) on the [CL1159](../cl1159_drop_switch/README.md) simulations. Apply the Desk 65 comparison budget of 100 ms after a delivered mark. Check both the second apparent low minus 40 ms and the exact second simulated contact, the latter for evaluation only. The benchmark asks how much time is available. The actual arm response to a new command can differ from the opening. The 40 ms lag may not apply to either camera. Keep both comparisons.

| Player | Two lows / releases | Median interval between lows | Positive time after 1 / 2 / 3 marks, optical | Median contact interval | Positive time after 1 / 2 / 3 marks, contact |
|---|---:|---:|---:|---:|---:|
| Desk 65 | 8/8 activations | 224 ms | 5 / 3 / 2 | Unknown | Unknown |
| Narrow | 25/32 | 304 ms | 25 / 25 / 20 | 307 ms | 24 / 23 / 17 |
| Wide | 29/32 | 304 ms | 29 / 29 / 23 | 298 ms | 28 / 27 / 20 |
| Mean memory | 26/32 | 296 ms | 26 / 26 / 21 | 293 ms | 25 / 24 / 18 |
| Frozen after setup | 27/32 | 304 ms | 27 / 27 / 24 | 300 ms | 26 / 25 / 20 |

Every simulation started. The same drops had paired lows and two physical contacts. Count the remainder as having no opportunity. The third mark left positive time on 20/32 wide drops under the actual simulated deadline vs 2/8 under the recorded optical comparison. All four players crossed the prespecified 25 percentage point difference using either simulated deadline. Median remaining time on wide at the third mark was +41 ms optically and +30 ms by contact, vs −31 ms optically on the recorded sample.

The real sample includes only activated attempts, the earlier physical controller moved during the opening, and simulations use a passive first bounce. Ball, blade and camera conditions differ. This finding describes the timing of these records, with no attribution to one cause. Challenge the learner on shorter first flights and varied capture lag before extrapolating. Keep long flights and count every release. Run `python -m scripts.continual.margin_gap`. Python CPU 1.22 seconds.
