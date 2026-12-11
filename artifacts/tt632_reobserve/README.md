# Does mid-swing reobservation earn more openings?

**No.** A new prediction at cue plus ten reduced imitation error in [TT631](../tt631_conditioned_motion/README.md) but changed none of the 24 opening outcomes against the initial prediction. Both saved the same three openings and lost the same two. Reobserving increased following returns from 12 to 14. Stop under the registered opening gate.

| Arm | First legal | Answered | Following legal |
|---|---:|---:|---:|
| Archived TT553 | 16 | 16 | 12 |
| Predict at +5 | 17 | 17 | 12 |
| Predict at +5 and +10 | 17 | 17 | 14 |
| Earlier TT612 overlap | 20 | 19 | 13 |

The TT630 prior-only readout starts at +5. Reobservation replaces the remaining ten references using a separate local fit from the current sensor packet at +10. Both use the same 1,210 teacher strokes, live TT553 on each control and ordinary TT553 after the target shot. All first ten commands matched. The TT612 result is an earlier comparison on these same historical TT595 starts. Fresh qualification remains separate.

The full physical comparisons took 98.6 CPU seconds. Both treatments repaired 15668, 14085 and 6209, and lost 9160 and 13584. All ten changed results vs stock passed independent native signed replay and clearance over 1,680 controls. Following chances depend on the actual earlier arm action and opponent response.

[Protocol](protocol.json) · [Results](summary.json) · [Signed checks](signed.json) · [Direct comparison](../../scripts/experimental/tt632_reobserve.py)

```bash
for i in 0 1 2; do python -m scripts.experimental.tt632_reobserve "$i" & done
wait
python -m scripts.experimental.tt632_report
```
