# CL1416 · A stationary start costs hits

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/still_start.py) · [Verification](../../scripts/continual/still_start_score.py) · [Results](results.json)

[CL1414](../cl1414_fixed_handle/README.md) repeated with the first empty movement replaced by one zero receipt, enough to initialize the actuator. Use zero initial tilt, relative wrist cues, 40 ms side and 50 ms wrist age, no initial blade identification. Prior joint response and ongoing feedback remain active. All five joint references stayed at rest through preparation on every first drop. This removes 109 exchanges at 30 Hz and 16.18–17.16° of measured initial joint path. It retains the external framing assistance, idle and preparation intervals and subsequent alignment. The comparison bundles the losses of motion history, wrist timing and absolute alignment.

| 32 offers each | Hits | Powered second / also third | First drops scoring | Before / during / after reversal in two rooms |
|---|---:|---:|---:|---:|
| Active, vision | 32 | 28 / 4 | 3/4 | 5 / 5 / 4 |
| Stationary, vision | 26 | 19 / 7 | 1/4 | 2 / 6 / 1 |
| Active, posterior | 29 | 26 / 3 | 3/4 | 5 / 4 / 4 |
| Stationary, posterior | 21 | 18 / 3 | 1/4 | 1 / 4 / 1 |

Both stationary players scored twice on first offer 141410 and zero on the other first offers. Each missed 141429 and held all four waits. No triple or run of eight. Median one. Public Desk 65 coverage on all four CL1342 measures fell from six to two for vision, five to four for posterior. Without active alignment posterior gained on 141402, 141404 and 141430 vs vision but lost on eight other drops. It tied at 35 and 55 mm and trailed at 40, 45 and 50 mm.

Across 22.60 matched seconds stationary posterior vs stationary vision gave 1.195 vs 1.637 measured rapid reversals/s, 2.611 vs 3.186 issued, 17.48 vs 17.79°/s median measured speed, 545 vs 538 jerk per speed and .562° vs .850° median travel over 133 ms after the last active command. Reduced motion did not preserve performance. Test initial visual transfer using earlier setups in [CL1417](../cl1417_wrist_prior/README.md).

Run `python -m scripts.continual.still_start 0` for the pilot, then `python -m scripts.continual.native_batch still_start 1 2 3 4` and slots 5–7. Run `python -m scripts.continual.still_start_score posterior`, then vision and finally without arguments. Generation 446.31 CPU s and verification 92.32 s excluding external processes.
