# Slow arrivals can outlast the learned drive

An independent Sol review identified contacts after the ten-command drive had already ended. Take all TT708 and TT710 ordinary drive histories where the public optical estimate at cue +10 implies more than 8.5 controls to y = −1.53 m. Both historical panels informed the diagnosis. These are 16 of 693 arrivals, including two openings.

| Intervention | Legal / 16 | Saved | Lost | Legal on 14 follow-ups |
|---|---:|---:|---:|---:|
| Ordinary | 5 | 0 | 0 | 5 |
| Extend final feedback | 5 | 1 | 1 | 5 |
| Wait before original drive | 7 | 3 | 1 | 7 |
| Wait and shift optical input | 11 | 6 | 0 | 10 |

Wait a whole number of ticks to bring the projected arrival back to approximately 6.5 controls, capped at six ticks. Hold the current reference while waiting. Recompute the direct movement on the projected optical reading, using a short gravity projection of the same public measurement. Apply actual encoder feedback throughout the shifted movement. No simulator or further ball reading is used to decide it. Both controls use the same number of added ticks. Every one of the 64 short signed tapes passed native reissue on its original approach. Total cost 112.2 CPU seconds.

Only the projected movement earned a separate [whole-game test](../tt733_clock_games/README.md). This is a post hoc subgroup with highly correlated receipts, including four from one point.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt732_stroke_clock.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt732_stroke_clock "$i" & done
wait
python -m scripts.experimental.tt732_stroke_clock report
```
