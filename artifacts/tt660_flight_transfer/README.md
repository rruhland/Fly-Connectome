# Can a different ball use a paid movement at a different clock?

**Clock alignment alone did little.** It rescued six transfers but spoiled three relative to moving the very same selected stroke at its original clock. Compared with matching the short path at the original clock, it gained one net return. Adding preceding ball positions left the count unchanged. Stop the alignment and history test before TT571.

| Feedback drive evaluated at cue +10 | Nominal legal / 148 | Faster sideways / 51 | Slower / 97 |
|---|---:|---:|---:|
| TT655 optical regression | 133 | 43 | 90 |
| Nearest current packet | 123 | 38 | 85 |
| Nearest short path | 122 | 39 | 83 |
| Nearest path with ±3 control shift | 123 | 40 | 83 |
| Same donor, shift removed | 120 | 37 | 83 |
| Aligned with preceding optical history | 123 | 39 | 84 |
| Shuffled history | 117 | 35 | 82 |
| Local regression on aligned examples | 136 | 44 | 92 |
| Local regression on history matches | 136 | 43 | 93 |

For each of 960 successful TT476 demonstrations, extract ten-control drives at seven clocks. Match against the observed ball position and its linear extrapolation over 100 ms. For the history comparison add positions from three and six controls earlier. Compare the best match per demonstration, so each movement contributes at most once to a readout. All variants use the same measured feedback gain and the same TT568 body state. A fresh Sol review independently suggested the alignment intervention and a coverage check.

The best five aligned donor options included a legal movement on 139 approaches. They could fix eight of the baseline's 15 modeled faults in hindsight. Neither regression gained the five required returns. The 0.5 m/s lateral-speed split is exploratory. Only 30 of 960 training examples exceeded that threshold, compared with 51/148 on TT568. Scoring took 35.5 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt660_flight_transfer.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt660_flight_transfer "$i" & done
wait
python -m scripts.experimental.tt660_report
```
