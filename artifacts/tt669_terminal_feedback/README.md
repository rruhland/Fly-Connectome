# Does an early tracking reflex transfer the paired advantage?

**Stop this controller.** Across the 59 native historical receives, earlier experience returned 47, and the pupil with paired practice returned 45. TT668's original preparation and original finish returned 50. The 56 achieved with the paired teacher treatment remain a hindsight comparison.

| Preparation and finish | Legal | Gained / lost vs original | Mean absolute lateral landing on legal shots |
|---|---:|---:|---:|
| Earlier experience | 47 | 5 / 8 | 19.2 cm |
| Adapted pupil | 45 | 3 / 8 | 13.9 cm |
| Pupil with actual TT667 finish | 45 | 3 / 8 | 14.9 cm |
| Actual preparation with pupil finish | 47 | 3 / 6 | 16.4 cm |

Adapting from the paired examples reduced joint RMS distance to the guide at the handoff from 100.2 to 92.5 mrad. The two diagnostic arms were separated by two legal shots, below the four that would have directed effort toward either half alone. Predicting the two parts separately can leave them incompatible.

We used the 516 TT655 differential movements to compile a ten-step linear tracking reflex with high weight on terminal errors, using a backward Riccati recursion offline. At cue and five ticks later predict the next five drives from the current optical vector using 960 paid public TT476 demonstrations. At +10 predict the usual TT655 drive. All stages react to current and preceding joint angles and integrated references. The adapted pupil adds context-dependent kernel regression on 57 nominally successful TT667 pairs, omitting the whole tested parent in each fold. TT476 training releases are also distinct from the parents and measured releases here.

This is an archived sight intervention with new native joint feedback. The first 11 optical vectors agreed across both TT652 physical preparations. We reused these vectors for the changed preparations, so this cannot certify live camera behavior. Each branch stops at the referee decision. No fresh starts. Cost was 4.9 CPU seconds to fit the prior and 198.8 for branch evaluation including prefixes.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt669_terminal_feedback.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt669_terminal_feedback "$i" & done
wait
python -m scripts.experimental.tt669_report
```
