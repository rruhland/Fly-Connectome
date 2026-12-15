# CL250 · A gripper reference reduces confusion under camera motion

[Protocol](PROTOCOL.md) · [Wrist rendering](../../scripts/continual/jaw_context.py) · [Recognition and scoring](../../scripts/continual/jaw_context_score.py) · [Results](results.json) · [Tests](../../tests/test_tool_context.py)

On a new camera schedule at the same 62 inputs, measure the blade's direction relative to two visible gripper edges. The reference comes from the RGB frame, without an external camera pose label. External cameras still supply the ball forecast. At each of 28 launches the virtual wrist mount changes orientation and position together. Compare with keys derived from the blade alone using the same [CL248](../cl248_context_recall/README.md) outcome memory.

| Key | Switches detected of 16 | False changes of 404 | Reversal schedule legal A / B | Final revisit A / B |
|---|---:|---:|---:|---:|
| Ignore wrist | 0 | 0 | 39 / 22 | 9 / 4 |
| Red pixel count | 14 | 139 | 48 / 19 | 14 / 4 |
| Solid angle | 14 | 125 | 47 / 23 | 13 / 6 |
| Blade vs image horizontal | 15 | 105 | 46 / 26 | 12 / 4 |
| Blade vs gripper | 15 | 38 | 53 / 26 | 14 / 7 |
| Clean wrist from CL248 | 16 | 0 | 52 / 29 | 13 / 7 |

**The gripper reference reduced false changes on both panels.** It missed the return to neutral at launch 13109. That first stroke was legal despite the miss. It detected all reversals in the schedules returning to the first twist, but made four and six false changes within those two panels. Its B reversal score was three below the clean camera. Both issues prevent advancement. Every image had a measurable blade and gripper. The 420 transitions include repeated input sequences across seven matched schedules for each panel.

On those same reversal orders, resetting instead of recalling on an image change scored 51 and 24. Recall gained two in each final block. The simpler cold action model scored 49 and 23. Wins only matched the full totals of 53 and 26. Faults only scored 41 and 22. Under a fixed altered tool the new reference returned 53 and 28 versus 53 and 30 ignoring the wrist. Neutral throughout gave 27 and 16 versus 27 and 14 ignoring the wrist. This provides an appearance comparison under new camera perturbations. The motor, inputs and outcomes are shared with CL247. There are no additional independent launches or real-arm observations.

Run `python -m scripts.continual.jaw_context 0`, repeat with 1 and 2, then `python -m scripts.continual.jaw_context_score` under CL161 settings. About 34.54 CPU seconds.
