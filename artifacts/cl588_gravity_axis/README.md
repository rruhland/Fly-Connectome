# CL588 · Which part of a table stroke should survive a change of goal?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/gravity_axis.py) · [Verifier](../../scripts/continual/gravity_axis_score.py) · [Evidence](results.json) · [Tests](../../tests/test_gravity_axis.py)

The table player's average forward and upward stroke was too large to imitate in [CL541](../cl541_table_reflex/README.md). On 221 successful CL166 returns, regress measured surface vertical velocity on incoming vertical velocity and **discard the intercept**. This removes the average action. The signed slope is −.05230. Apply it directly to incoming vertical motion with the CL541 transverse response and table-trained joint inverse. No outgoing ball labels, prescribed speed, height, location or maintenance formula enter this slope. Legacy initialization computes an old coefficient which is overwritten before movement. Static survey correction still uses its earlier calibration.

This is exploratory. Gravity was chosen after examining the table data. The number is strikingly close in magnitude to the CL542 designed compensation (.05276), whose input uses total speed. [CL589](../cl589_vertical_scope/README.md) tests whether this is general. The transfer rule assumes a level nominal starting pose, gravity-aligned coordinates, calibrated optical body geometry and an estimated encounter time. A mask gives every role the identical first passive contact before allowing visual feedback. These results measure continuation. See [CL591](../cl591_first_response/README.md) for immediate response.

| Consecutive qualifying flights within six seconds | High A | High B | Shifted A | Shifted B | Total |
|---|---:|---:|---:|---:|---:|
| Success slope | 16 | 8 | 14 | 9 | 47 |
| Frozen joint inverse | 14 | 8 | 14 | 9 | 45 |
| Empty joint inverse | 5 | 4 | 6 | 4 | 19 |
| Failure slope −.04442 | 10 | 7 | 13 | 6 | 36 |
| Shuffled slope −.00355 | 6 | 3 | 8 | 5 | 22 |
| CL580 stationary | 2 | 3 | 2 | 3 | 10 |
| CL580 fixed effort | 13 | 8 | 9 | 9 | 39 |
| CL580 maintenance | 12 | 8 | 15 | 8 | 43 |

A and B refer to the first and second releases on each rig, with damping .74 and 1.46. The learned rule won on all four over empty, shuffled and mistakes. Updating beat frozen by two on a single censored drop. First action differences from frozen were at ticks 102, 74, 84 and 106. Skill transfer passed, the learning comparison failed. The blank arm shares steering and effort. The success controller reached the six-second cap twice. Maximum motor p99 was 6.06 ms under simulation load. This excludes camera processing and transport. Simulated motion only.

Use CL524 settings and run `python -m scripts.continual.native_batch gravity_axis 0 1 2 3` first. Run `python -m scripts.continual.gravity_axis_score`. Primary implemented and verified this study. Reported CPU seconds were 412.71.
