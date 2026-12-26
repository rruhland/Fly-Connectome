# CL1442 · Renew the flight estimate during active play

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/renew_motion.cjs) · [Simulation](../../scripts/continual/renew_motion.py) · [Verification](../../scripts/continual/renew_motion_score.py) · [Results](results.json) · [Tests](../../tests/test_renew_motion.py)

**Refreshing the forecast took the online player from zero to seven three-hit runs on the livelier surfaces.** Learning about the arm added two hits there and five on the original surfaces compared with freezing that knowledge. The first drop in every setup was identical across the two renewed players. On the livelier surfaces the extra rapid direction changes rule out deployment.

Each row uses four setups with eight simulated releases and one hold each. The same launch seeds recur across rows. The first contact is free. Count consecutive subsequent contacts with upward paddle speed above 50 mm/s and ball rise at least 45 mm. Each triple requires four contacts. All 128 releases activated and all 16 holds stayed inactive. These are development comparisons. The motor has prior bounce practice and the arm starts with a response learned in table tennis.

| Surface and player | Powered by setup | First releases | Total | Drops with ≥1 / ≥2 / ≥3 / ≥4 | Median |
|---|---|---|---:|---|---:|
| [Original](../cl1420_as_placed/README.md), previous online | 4, 2, 6, 12 | 1, 0, 0, 2 | 24 | 17 / 7 / 0 / 0 | 1 |
| Renewed frozen | 5, 2, 3, 10 | 1, 0, 0, 2 | 20 | 15 / 5 / 0 / 0 | 0 |
| Renewed online | 4, 2, 6, 13 | 1, 0, 0, 2 | 25 | 17 / 7 / 1 / 0 | 1 |
| [Livelier](../cl1434_lively_surface/README.md), previous online | 4, 6, 11, 12 | 1, 2, 1, 2 | 33 | 20 / 13 / 0 / 0 | 1 |
| Renewed frozen | 5, 7, 14, 13 | 1, 3, 1, 2 | 39 | 20 / 11 / 7 / 1 | 1 |
| Renewed online | 5, 7, 14, 15 | 1, 3, 1, 2 | 41 | 21 / 13 / 7 / 0 | 1 |

## What changed

Once the public optical observer has revised its forecast at least twice and that arrival is due, use the [CL1438](../cl1438_renew_lift/README.md) equal-height estimate to feed the existing learned pitch motor. Add one period of 60 times the magnitude of downward optical speed divided by 9.81, bounded to 3–12 exchanges. A new approach supplies its own estimated time until due. Without another observation the period runs out. The readout directly changes three joint references at each exchange with the existing step, acceleration and position limits. The inherited opening, other axes, calibration, optical expiry and safety checks stay in place. This is an explicit physics assumption in the time input.

Only the online arm profile writes measured responses to issued increments between activations. Both players keep the same camera learning mechanism. Initial actions matched the previous player until renewal on each first release. Subsequent activations can differ earlier through learning. Native replay and independent Python reconstruction checked the input clock, bounded commands, applied clipping and arm response. In original setup two, releases 142015 and 142017 had distinct launches but identical quantized movements in the online trial. Count both offers and skip writing the second identical movement in simulation. The [offline reader](../cl1444_renew_stream/README.md) shows a separate floating point identity problem.

## Gains and losses

- On .760 / .840 every setup earned a triple. Against the previous online player seven starts improved, including 142031 from zero to three. One dropped back on 142035. Against renewed frozen, three gained and four lost. The net gain came from setup four. Before, during and after the surface change, online earned 15 / 14 / 12 vs frozen 16 / 10 / 13. At rise thresholds 35 / 40 / 45 / 50 / 55 mm, online earned 41 / 41 / 41 / 40 / 40.
- On .565 / .680, 142033 gained one against the previous online player. Against renewed frozen, five starts gained and one lost. Phases were 9 / 9 / 7 vs 7 / 7 / 6. Threshold totals were 29 / 28 / 25 / 22 / 20.

| Online renewed vs previous | Matched s | Issued rapid turns/s | Measured rapid turns/s | Issued jerk/speed | Measured jerk/speed | Travel over next 133 ms |
|---|---:|---|---|---|---|---|
| Livelier | 28.77 | 2.121 / .834 | .939 / .626 | 576 / 580 | 510 / 515 | 1.411° / 1.154° |
| Original | 23.37 | 4.365 / 3.595 | 1.241 / 1.327 | 671 / 661 | 554 / 551 | .578° / .800° |

Paired time excludes unmatched suffixes. The last column gives median measured travel after commands. Test the [alternative motor](../cl1446_recovery_fit/README.md) and [localize rapid turns](../cl1447_departure_turns/README.md). The [physical recording comparison](../cl1443_desk_window/README.md) identifies missing optical evidence long before the last strike. These results establish neither real-arm performance nor transfer to a new skill without motor practice.

Rebuild from the repository root with the public recording commit available locally. Run `python -m scripts.continual.native_batch renew_motion 0 1 2 3` and repeat for 4–7, 8–11 and 12–15. Run `python -m scripts.continual.renew_motion_score cl1434 vision`, repeat with cl1420, then repeat both with frozen. Run the scorer without arguments. Generation used 765.75 CPU seconds for completed slots and replay and scoring about 162 s excluding Node, retries and repeated scoring.
