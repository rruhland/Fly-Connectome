# CL283 · The wrist cue helps after a change, but later writes interfere

[Protocol](PROTOCOL.md) · [Native actions](../../scripts/continual/wrist_switch_trials.py) · [Learning](../../scripts/continual/wrist_switch.py) · [Scores](results.json)

Use the [CL282](../cl282_wrist_edge/README.md) wrist reader after twelve visual practice attempts. Each decision uses the current compact gripper RGB view for the tool and the historical external stereo track for the ball. Each memory receives only the award from the selected movement. The surface observer reads the pre-contact optical error, shared across movements and verified to precede the earliest nominal contact by .875 controls or more to rounding. This permits native grading at all three commanded offsets before selecting a movement.

Each of 40 historical first replies occurs six times in the mixed comparison. Three phases of two-shot tool changes cross two starting orders for the alternating table. Each of the three launch groups and each schedule starts independently. First after change excludes the initial shot. Stability requires the action at ±1 mm. The two right columns vary the mount while keeping the table fixed. There are no complete games here.

| Rule | Mixed / 240 | Stable | First after tool change / 108 | Regular table / 120 | Muted table / 120 |
|---|---:|---:|---:|---:|---:|
| Online visual and table | 122 | 89 | 59 | 89 | 44 |
| Freeze visual associations | 128 | 95 | 62 | 91 | 46 |
| No prior visual attempts | 109 | 78 | 46 | 76 | 37 |
| No adjustment | 93 | 64 | 39 | 81 | 12 |
| Surface only | 113 | 80 | 52 | 81 | 42 |
| Tool belief without images | 102 | 70 | 48 | 71 | 38 |
| Symmetric likelihood | 126 | 93 | 60 | 88 | 47 |
| Full visual practice | 128 | 95 | 62 | 91 | 46 |
| Two edges | 121 | 89 | 60 | 90 | 44 |
| Shuffle visual practice | 115 | 82 | 53 | 84 | 39 |
| Forget surface on recognition | 125 | 89 | 59 | 89 | 50 |
| No surface writes | 100 | 67 | 43 | 89 | 10 |
| Supplied counter-rotation | 128 | 95 | 62 | 91 | 46 |

The full learner improved on no prior visual experience in all groups for both metrics. Relative to the nonvisual belief the first-after-change counts were 27 vs 20, 20 vs 14 and **12 vs 14**. The last group missed the advancement threshold. The full learner had 20 saves and seven displacements over starting without visual attempts. Removing the most favorable launch leaves +9. With neutral equipment on the regular table it gave 29 legal vs 30 without adjustment. The standard player remains unchanged.

The frozen visual memory matched the supplied adjustment on every mixed decision. Later writes changed 34 choices, usually to no compensation, costing six wins and gaining none. Keep surface changes distinct from image evidence. Examine the exact same chosen history before changing the learner.

Run wrist_switch_trials under scripts.continual with slots 0, 1 and 2, then wrist_switch_score under CL161 settings. The 2,079 native branches used 89.19 worker CPU seconds. Scoring used 3.00 seconds.
