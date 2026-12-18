# CL523 · A promising reversal fails the reverse-direction test

[Plan](PROTOCOL.md) · [Fresh starts](../tt2423_cl523_roster/allocation.json) · [Player](../../scripts/continual/rolling_mode.py) · [Verification](../../scripts/continual/rolling_mode_score.py) · [Results](results.json)

Each player started with its own copy of the table skill. CL486 carried a fitted optical correction across all 24 starts. At the second rising incoming sample after a fall, the proposed player also shifted the remaining joint commands along the fourth principal direction of local demonstrations, half a standard deviation toward the new forecast. This was the best fixed variation in hindsight on [CL515](../cl515_rebound_authority/README.md). The reverse control flips that direction. The unit control uses the proposed change with a fixed optical coefficient. The mode itself is fixed during play.

| Player | Legal returns | Median | Immediate faults | First / second half | Best |
|---|---:|---:|---:|---:|---:|
| Rolling | 42 | 1.5 | 5 | 23 / 19 | 6 |
| Toward | 67 | 2 | 5 | 35 / 32 | 17 |
| Away | 69 | 1 | 5 | 36 / 33 | 14 |
| Toward with unit gain | 68 | 2 | 5 | 36 / 32 | 9 |

**Stop this change.** Toward lengthened nine starts and shortened two against rolling, for +25 and still +11 after excluding the largest improvement. Against away it lost one return in each half. Against unit it lengthened two and shortened four. One initial fault saved against rolling was offset by a lost opening win. All 20 opening faults across policies involved contact, and launches 9490, 9822, 4787 and 14798 failed immediately for all four. Separate the ability to intercept from control of the departing ball. Keep both independent results for the unchanged player. On [CL488](../cl488_fresh_revision/README.md) it scored 98, median 3.5 with zero immediate faults. Across the two 24-start panels its descriptive median is 2, with memory restarted between panels.

## Checks

An independent native replay checked all 96 games. The scorer reconstructed reversal times and forecasts from public observations. All four players had two replacement serves on the same start for an unplayable feed at zero, without score. Opponents returned every legal arm shot on each path. The matched opening assignments and reactive trajectories preclude treating these as independent samples of reliability.

For toward, 47 of 67 replies changed multiple dimensions, including 25 repeated changes by the inherited metric. Lateral position changed substantially 31 times, depth 32, pace 41, angle nine, rise 24 and spin 26. All 67 logged the switch sector and first selected index. Forty had regular family labels, 19 depth, seven arc and one lacked a label. Eight low choices were selected. Of 48 rebound searches, 17 reported a reachable option. This field records availability only. Full reachable area and human-like pace variation remain open. Its policy p99 was 1.97 ms with four overruns in 9,652 ticks, while the whole simulation loop exceeded budget on 2,043. These are still assisted table players with a cue, movement library and recovery.

Use CL510 settings. Preserve the existing assignment. For a clean reproduction run `python -m scripts.continual.native_batch rolling_mode 0 1 2 3` then repeat with slots 4–7. Run `python -m scripts.continual.rolling_mode_score` to check the saved games. Primary, 1,447.86 worker CPU seconds, 322.16 seconds elapsed for play and 235.52 for replay.
