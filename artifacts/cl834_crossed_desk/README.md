# CL834 · More early strikes across new combinations came with rougher motion

[Protocol](PROTOCOL.md) · [Generation](../../scripts/continual/crossed_desk.py) · [Calibration captures](observations.json) · [Replay](../../scripts/continual/crossed_desk_score.py) · [Scores](results.json) · [Tests](../../tests/test_crossed_desk.py)

**Keep the body reference as a research control. Neither calibration nor within-drop learning met the full criteria.** On 18 fresh first drops the static estimate gained four pairs and four runs through the fourth hit, without displacing either. It also traded one missed release for another and increased two measures of movement irregularity. Pitch updates after calibration gained two pairs over a frozen response and reached the desired height more often, but neither new pair occurred on the flexible blade.

## Matched outcomes at two seconds

Each tool has nine releases. Cross three ball restitutions with three recurrent response signs. Within each tool each tilt occurs once with each sign and with each restitution. The three factors are pairwise balanced. Only nine of 27 possible triples occur on each tool. Use six new external rolls and backgrounds with the same wall during calibration and play. The initial reference still uses a separate five-frame static rendering of the robot. During play use original CL828 acquisition without the visible housing. See [CL829](../cl829_gripper_reference/README.md) for assumptions, especially **fixed-center nominal grip**. Use [CL833](../cl833_fixed_direction/README.md)'s preparation, motion history and fixed orientation in all arms.

| Controller | Active second | Pairs | Through four | Active / in band | Edge / settled / open | Ready at end |
|---|---:|---:|---:|---:|---:|---:|
| Zero adjustment, updating | 12 | 5 | 3 | 24 / 5 | 13 / 2 / 3 | 4 |
| Visual adjustment, updating | 11 | 9 | 7 | 38 / 12 | 6 / 6 / 6 | 5 |
| Visual adjustment, frozen response | 12 | 7 | 5 | 33 / 4 | 7 / 7 / 4 | 6 |

[Definitions and extra training](../cl828_drive_gain/README.md). The first contact was passive. Pairs require active hits two and three. Through four requires active hits two through four. All controllers had a best run of five by the cutoff, with some still playing. No complete-run or retention claim. The frozen variant disables within-offer pitch response regression only. Frozen and updating receive identical estimates and preparations. Visual adjustment reduced worst realized starting pitch from 2.50° to .65°.

- **Calibration** gained pairs on 83403, 83407, 83409 and 83414, all in the roll mode. Gains were two per tilt sign and three rigid vs one flexible. Through-fourth gains were on 83403, 83404, 83407 and 83414. Removing the best group separately for each metric leaves gains of two and three. Two previously active seconds were lost. Misses moved from 83401 and 83411 to 83401 and 83410. No early activation or response after preparation in six held waits per condition. Median actual motion onset was 300 ms throughout.
- **Within-drop learning** gained pairs on 83405 and 83409, through fourth on 83402 and 83404. Removing the best group leaves one extra of each. One active second was lost. There was no pair gain at negative tilt or on the flexible tool. No pair or through-fourth losses. With only six settings this does not identify a cause of the difference between tools.

## Actual simulated joint motion during play

| Controller | Speed °/s | Reversals | Reversals / moving s | Jerk / speed s⁻² | Path after expiry ° | Worst speed / reversals / jerk per speed |
|---|---:|---:|---:|---:|---:|---:|
| Zero, updating | 14.37 | 12.5 | 14.70 | 617 | 1.77 | 17.19 / 33 / 872 |
| Visual, updating | 14.84 | 22 | 17.07 | 706 | 1.74 | 17.38 / 33 / 967 |
| Visual, frozen | 12.59 | 18.5 | 17.08 | 705 | 1.46 | 14.10 / 34 / 908 |

Medians except for the final column, which gives maxima across per-offer metrics. The worst reversal rates were 19.80, 20.57 and 20.00 per moving second. Jerk per speed rose 14.5% and reversal rate 16.1% with adjustment against the original updating learner. Both exceed the 10% margin. Total reversals also reflect longer play. Path after expiry includes unequal durations. Resolve movement at matched time and stroke count before changing the motor. Keep the [CL832](../cl832_ready_settling/README.md) hold tests.

No real camera validation, active hardware, pure table transfer or sustained result. The [CL831](../cl831_rigid_landmarks/README.md) placement failure and [CL824](../cl824_support_witness/README.md) false starts still apply. Run with [CL829 settings](../cl829_gripper_reference/README.md), pinned public Desk 65 and Node. About 229.41 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.crossed_desk
python -m scripts.continual.crossed_desk_score
python -m pytest -q tests/test_crossed_desk.py
```
