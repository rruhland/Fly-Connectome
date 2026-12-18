# CL514 · The incoming bounce amplifies small changes

[Plan](PROTOCOL.md) · [Diagnostic](../../scripts/continual/phase_cost.py) · [Evidence](results.json) · [Tests](../../tests/test_rolling_teacher.py)

We isolated the ball at each [CL510](../cl510_rolling_cuts/README.md) decision. Following [TT2217](../../scripts/experimental/tt2217_bounce_precision.py) and [TT2218](../../scripts/experimental/tt2218_bounce_phase.py), integrate the no-arm trajectory through the table bounce to y = −1.53 m. Compare initial heights 1 mm above and below the original to the original at that rate. Take the larger absolute crossing-height difference for each input. Use native 480 Hz and repeat at 3,840 Hz with contact parameters fixed. The nominal 480 Hz estimate agreed within 0.000001 mm on all 92 available comparisons to an independent continuation from the recorded table separation. The 650 ms forecast window yielded no crossings on the last offer of 4761 in any of its six trials. Keep that offer in all original game and teacher scores.

| CL513 outcome or prior win | Complete / all | Median change at 480 Hz | Above 10 mm | Median change at 3,840 Hz | Above 10 mm |
|---|---:|---:|---:|---:|---:|
| Previous win | 69 / 69 | 22.58 mm | 58 | 1.73 mm | 0 |
| One movement covers all | 9 / 9 | 23.63 mm | 7 | 1.10 mm | 0 |
| Needs separate movements | 1 / 1 | 28.50 mm | 1 | 2.05 mm | 0 |
| At least one uncovered input | 13 / 14 | 24.95 mm | 12 | 1.43 mm | 0 |

The uncovered median fell 94% at the finer rate. For 14177, the same pre-bounce vertical offsets produced crossing heights of 1.283, 1.319 and 1.246 m in original, lower and higher order. At the finer rate the three heights lay within 1 mm of each other. On 14892 the original was 62 mm higher than the lower variant at the native rate.

The sensitivity occurs on many wins as well. It does not independently explain the low median. Altering integration also alters the nominal incoming shots, by a median 14.13 mm among prior wins. These diagnostics cannot identify which physical regime the real setup resembles. **Keep native scoring.** Report nominal and shifted counts separately. A 1 mm pre-bounce perturbation can test a substantially different arrival. Measure how much of that difference becomes visible while joint changes are still effective. No alternative-rate policy, game, or result was submitted for qualification.

Use CL510 settings and run `python -m scripts.continual.phase_cost`. Primary, 11.00 CPU seconds in 21.18 seconds elapsed.
