# CL1816 · Train on the following movement instead of rehearsing the last one

**Do not advance this rule.** The fitted rule added one power across 40 later releases on fixed films, with three gains against two losses. Measured rapid turns rose from 32 to 43. The net gain became −1 after excluding the best of eight histories. Both timing floors fell and the total training utility on held cases was negative. A useful change exists for some drops. The past action's optimum transfers poorly.

## What the test separates

On [CL1813](../cl1813_repeat_land/README.md)'s baseline landing histories replay 48 paired changes plus the reference. Each is a smooth change to three separate joint rate readouts indexed by the current optical time to the encounter. The low-order Legendre coefficients decay with order. The largest offset among all joints and knots is four encoder counts per interval. The usual limits and online response learning still operate. All 48 commands and measured pitch tapes for the references, including 181311 with no activation, matched exactly. No active window there means no alternative action, unchanged commands, zero powers and zero differential cost. The first scan omitted handling that empty window. All groups were rebuilt before fitting.

In [each held history](../../scripts/continual/next_advantage_fit.py), predict the value of a movement change from outcomes in the other seven histories. Targets include contact speed, height, lateral margin, timing and a motion penalty. Only simulation training and grading use these outcomes. The public inputs use the three estimates of arm response, starting encoder positions and the [previous error](../cl1815_message_cross/README.md) with its distances in position and response. Fit the advantage by linear regression and choose the highest including no change. Shuffle rotates the entire earlier error and distance vector by one training history while preserving exposure number. History updates always use the original landing motion. No optical re-rendering after divergence. This screen cannot establish the effects of an actual sequence of changed actions.

| 40 later drops | Powers | Gains / losses | 50 mm | Floors 45 / 50 | Rapid measured / issued | Repeat / change / restore |
|---|---:|---|---:|---|---|---|
| No change | 63 | 0 / 0 | 60 | 58 / 55 | 32 / 27 | 38 / 13 / 12 |
| Constant from training | 63 | 0 / 0 | 60 | 57 / 55 | 32 / 26 | 38 / 13 / 12 |
| Ready only | 58 | 1 / 6 | 54 | 54 / 51 | 49 / 36 | 35 / 12 / 11 |
| Earlier error and distances | 62 | 0 / 1 | 59 | 57 / 54 | 31 / 33 | 38 / 13 / 11 |
| Ready and earlier experience | 64 | 3 / 2 | 57 | 57 / 54 | 43 / 33 | 39 / 13 / 12 |
| Shuffled training | 62 | 1 / 2 | 59 | 56 / 55 | 47 / 35 | 36 / 13 / 13 |
| Diagnostic, best score on previous drop | 58 | 2 / 7 | 57 | 56 / 54 | 33 / 28 | 33 / 12 / 13 |
| Diagnostic, best score on current drop | 70 | 7 / 0 | 68 | 66 / 62 | 6 / 9 | 43 / 13 / 14 |

Turns cover the active pitch window, with pre-motion reference and stop as defined by [the earlier cost](../../scripts/continual/paired_spin_drive.py). Compare only within this table. Choosing by previous outcomes displaced one opening. Full inputs displaced none and changed 37 of 40 command tapes. The best score on the current offer would get two through four, unavailable without hidden outcomes.

**Different sources of failure.** On 20 weaker-material cases, only three of 1,920 changes added even one nominal power, across two offers. Even optimizing nominal count in hindsight gives 25 vs 23. On the other 20, 67 of 1,920 helped across six offers, reaching at most 46 vs 40. Overall, changing a rate within this family leaves 32 of 40 drops unimproved even with perfect hindsight. Try changing movement timing and available travel before the short return, and preserving lateral clearance across long flights. Measure the impact on actual rate limits and motion smoothness. Repeating the previous optimal movement is a poor target here.

150.20 CPU s on final scans and scoring. Every action variant retained common historical imagery and expiry. No earlier deployment or hardware behavior changes.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/next_advantage.py) · [Tests](../../tests/test_next_advantage.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.next_advantage 0 1 2 3 4 5 6 7
.venv/bin/python -m scripts.continual.next_advantage_fit
.venv/bin/python -m pytest -q tests/test_next_advantage.py
```
