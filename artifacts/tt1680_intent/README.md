# Correct an onset trajectory with a delayed observation

On 92 later historical approaches the online correction saved three faults but displaced five wins. Keep the incumbent. All 44 chosen successes updated motion memory. This changed 32 subsequent substituted command sequences relative to freezing memory, with no change to a single award.

| Applied rule | Legal | Saved | Retained of 46 |
|---|---:|---:|---:|
| Incumbent | 46 | 0 | 46 |
| Onset schedule on alert | 44 | 2 | 42 |
| Body correction on alert | 43 | 2 | 41 |
| Camera and body on alert, frozen | 44 | 3 | 41 |
| Camera and body on alert, online | 44 | 3 | 41 |
| Apply every proposed online trajectory | 30 | 8 | 22 |

The last row measures coverage by scoring every proposal at the gated online player's memory. Its unused outcomes never enter memory. The online player earned 7/15 on TT1502, 12/25 on TT1507, 16/29 on TT1543 and 9/23 on TT1605. The respective incumbent counts were 5, 13, 17 and 11.

## What the player learns

Each of 486 successful [TT1453](../tt1453_motion_prior/README.md) traces supplies an onset observation, the [TT1546](../tt1546_early_alert/README.md) camera and body reading six controls later, and 14 following joint references. The onset observation sets Gaussian weights over all traces and fixes the phase and wing. The weighted means predict both the delayed reading and the reference curve. A local ridge fit maps departures from that reading to deviations of the curve. Clip each correction at 0.15 radians. Track each resulting joint reference at up to 0.8 normalized rate from the actual reference at control six. All roles share the ordinary first six controls.

The development panel had 82 mixed approaches. Two fits tied at 30 unconditional returns. The prescribed first tie gave width 0.55 and ridge 0.1. Gating on the mixed-trained fault estimate above 0.5 retained 43 of 46 and saved one on this panel. Development alerts excluded the corresponding launch and physical release. The mixed records repeat the frozen column for online because incremental memory only starts on the later deliveries.

Earlier practice, mixed and later groups have disjoint launches and physical release fingerprints. The later sequence follows archive order. Only a chosen win adds the issued joint reference curve to the conditional fit. For short incumbent windows hold the last command reference after the window. The alert stays fixed. The evaluator reissued every original command sequence separately and checked all 174 awards and touches plus separation velocity at contacts. Future approaches are those originally reached by the incumbent. This design measures isolated command changes and cannot establish live streaks.

[Protocol](protocol.json) · [Scores](summary.json) · [Runner](../../scripts/experimental/tt1680_intent.py) · [Tests](../../tests/test_tt1680_intent.py) · [Learned amplitude follow-up](../tt1681_gain/README.md)
