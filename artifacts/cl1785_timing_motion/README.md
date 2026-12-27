# CL1785 · Separate the early movement from learning when to use it

**Earlier motion reduced measured jerk over the first affected stroke in 25 of 27 changed games against the original. Updating the timing estimate increased it in six of nine changed games against frozen.** These comparisons cover different sets of shots. Keep the stock player.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/timing_motion.py) · [Results](results.json) · [Tests](../../tests/test_timing_motion.py) · [Hashes](files.sha256) · [Parent comparison](../cl1777_rally_reuse/README.md)

A separate review of [CL1777](../cl1777_rally_reuse/README.md) raised a concern about local movements being hidden by changes in game length. Match the incoming shot through the first different write, verify the same opponent contact and near bounce, then compare through the earlier contact step or game end, excluding that step. Also measure onset using eight writes including the first changed one and up to two preceding writes. For each pair use equal lengths. Pool squared differences over the five joints within each comparison. Differentiate the measured position at 60 Hz. No derivative spans two games. A constant zero speed leaves normalized jerk undefined.

| Intervals | Measured increments per side | Speed rad/s | Absolute jerk rad/s³ | Jerk / speed s⁻² | Velocity variation per s |
|---|---:|---|---|---|---|
| 27 onsets, original → update | 243 | .60 → .98 | 933 → 750 | 1561 → 761 | 30.5 → 44.5 |
| 27 strokes, original → update | 899 | 1.35 → 1.26 | 732 → 505 | 543 → 400 | 31.5 → 27.1 |
| Nine onsets, frozen → update | 81 | .75 → .67 | 629 → 677 | 835 → 1013 | 34.6 → 28.0 |
| Nine strokes, frozen → update | 274 | 1.31 → 1.36 | 490 → 563 | 373 → 413 | 26.5 → 28.4 |

No measured rapid turns in the nine matched strokes on either side. The fourth and fifth axes went from 699 and 656 to 814 and 771 rad/s³ respectively. Across full unequal games absolute jerk was 1051 original, 1049 frozen and 1056 updating. Only the normalized measure slightly favored updating across whole games. These are simulation derivatives. Physical compliance and vibration can change them.

The two timing players received exactly the same effort target at the first changed decision on all nine starts. The updating decision classified five of those targets correctly. All eleven extra returns occurred later. Six came from three games where the updating rule waited despite a high target. The other five came from two games where it classified the cue correctly. This weakens the interpretation that learning more accurate timing labels is what improved play. Test what happens to *subsequent* opponents' returns and recovery cost. Used 3.29 CPU seconds.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.timing_motion
.venv/bin/python -m pytest -q tests/test_timing_motion.py
```
