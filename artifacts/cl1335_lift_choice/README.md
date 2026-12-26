# CL1335 · More consecutive returns with fewer rapid reversals

[Protocol](PROTOCOL.md) · [Fit](../../scripts/continual/lift_choice_fit.py) · [Weights](fit.json) · [Motor](../../scripts/continual/lift_choice.cjs) · [Sessions](../../scripts/continual/lift_choice.py) · [Verification](../../scripts/continual/lift_choice_score.py) · [Results](results.json)

**The new motor made six powered pairs vs three for CL1296, with rapid reversals down 66% at higher speed.** Retaining the previous rebound estimate gained one pair and cost three single returns versus using .55 until the first current optical correction. Keep the fixed opening estimate as a practical comparison. Both versions learn from the current camera and earlier arm movements.

Use the two readouts from [CL1334](../cl1334_follow_energy/README.md). Train six coefficients to weight their bounded increments from estimated time, rebound ratio and approach speed. The training selection panel scored 295 powered second contacts and 84 pairs on 384 examples. Always using delayed credit gave 295 and 83 pairs. The gain over that pure motor is small and untested in full feedback. The comparison below measures the whole motor change and separately the contribution of carrying one optical estimate.

| CL1296 development setups | CL1296 | New, fixed opening | New, carried opening |
|---|---:|---:|---:|
| Total powered hits / 32 drops | 24 | 31 | 29 |
| Powered second contacts | 21 | 26 | 23 |
| Consecutive pairs | 3 | 5 | 6 |
| Total on 16 weaker rebounds | 8 | 12 | 10 |
| First of four rooms | 2 | 3 | 3 |
| Next four | 5 | 5 | 5 |
| Eight rebound changes | 4 | 9 | 7 |
| Eight final restored offers | 6 | 7 | 7 |
| Total hits per room | 8,6,6,4 | 8,7,10,6 | 9,7,9,4 |
| Edge exits | 24 | 24 | 25 |

The carried version added singles 129606, 129612 and 129622 and lost 129613 vs CL1296. It added pairs on 129616, 129619 and 129624 without losing any. Relative to fixed opening, it gained the second hit on 129604 but lost 129621, 129631 and 129633. All players missed activation 129628, left all held controls inactive and had no sustained warnings. All scored median one and best two with no triple, eight or target height success. No weak pair.

Compared with CL1296 over 22.90 matched seconds, carried opening reduced rapid reversals from 2.05 to .70/s and median jerk per speed from 580 to 489/s², with median speed 17.06 to 19.59. Over 23.87 matched seconds against fixed opening the carried version was slightly rougher at .80 vs .50 rapid reversals/s and 495 vs 489/s². Measured simulated joint motion includes a recorded settling disturbance. Real arm motion remains unverified. These are reused development rooms, with camera and grip preparation, skill practice, independent release checks and stop rules. See [CL1336](../cl1336_changing_arm/README.md) for changing joint response.

Run `python -m scripts.continual.lift_choice_fit`, then `python -m scripts.continual.native_batch lift_choice 0 1 2 3` and repeat with 4–7. Run `python -m scripts.continual.lift_choice_score` with each of `online` and `fixed` as the last argument to regenerate audits, then omit it to combine. CPU 12.39, 378.40 and 116.35 s excluding external processes.
