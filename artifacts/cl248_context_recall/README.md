# CL248 · Seeing a change helps more than recalling a correction

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/context_recall.py) · [Evaluation](../../scripts/continual/context_score.py) · [Results](results.json)

At each public cue from [CL247](../cl247_tool_repeat/README.md), measure the red blade area in a compact gripper RGB view. Within 5% of a previously seen area, recall the posterior learned for that appearance from earlier outcomes. Otherwise open a new memory with the same initial uncertainty. The learner knows neither the twist nor how it affects visual area. Area ranges were inspected before this development test. The appearance itself is a reliable label in this setting. External cameras still provide the ball forecast. Two starting signs reuse the same 62 inputs in opposite switch orders.

| Player | A first → opposite → revisit | B first → opposite → revisit | Stable revisit A / B | Neutral final block A / B |
|---|---:|---:|---:|---:|
| No wrist | 15 → 15 → 9 | 13 → 5 → 4 | 6 / 3 | 14 / 7 |
| Reset on a launch of faults under correction | 14 → 18 → 10 | 13 → 9 → 4 | 7 / 3 | 14 / 8 |
| Reset on visual change | 15 → 24 → 14 | 13 → 9 → 5 | 10 / 3 | 12 / 8 |
| Recall by appearance | 15 → 24 → 13 | 13 → 9 → 7 | 10 / 4 | 12 / 8 |
| Recall with cold response | 12 → 23 → 13 | 12 → 9 → 6 | 9 / 4 | 12 / 8 |
| Recall from wins only | 15 → 24 → 14 | 13 → 9 → 7 | 10 / 4 | 14 / 8 |
| Recall from faults only | 12 → 17 → 11 | 10 → 9 → 4 | 9 / 4 | 12 / 8 |

The image key detected both switches in both orders on each panel with zero false changes on the constant tools. Reset on image change matched informed reset. Compared with sharing a single posterior, visual recall gained 13 and seven returns on the two reversal schedules pooled by panel. Against reset it lost one and gained two on revisit. Removing the largest paired launch gain on each panel left −1 and 0. The preregistered retention and joint feedback criteria failed. Randomizing which of three mounted tools appeared in the wrist image each launch gave median revisits of nine and four. Full scored 13 and seven.

On the constant altered tools the fault alarm fell from 53 to 50 and 30 to 26 relative to the single posterior. It cleared the memory even when a difficult shot was the reason for the fault. Last result alone and with the alarm each earned 38 and 22. Keep visual detection as a control. [Test camera changes](../cl249_camera_context/PROTOCOL.md) before extrapolating from clean simulated wrist images.

Run `python -m scripts.continual.context_score` under CL161 settings. About 1.08 CPU seconds on cached interventions.
