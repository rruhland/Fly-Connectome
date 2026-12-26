# CL1311 · Keep grip geometry separate from flight lessons

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/grip_residual.py) · [Verification](../../scripts/continual/grip_residual_score.py) · [Data](results.json)

**The smoother player recovered the lost pair, but its gains were confined to one room.** The original CL1296 remains the comparison player. Across 32 simulated releases per condition, the new player had the same total number of powered hits. It gained one pair and lost a powered second contact.

Use the current wrist appearance and visual anchor for grip geometry. Separately average earlier apparent flight tilt minus measured pitch and visual tilt with one zero prior. The online variant adds this session correction to the visual estimate. Geometry alone omits the correction. Both retain CL1310 motion limits and other online learning. The last two columns score the effective offset used for play against simulated grip tilt. A useful flight correction can be physically inaccurate as a grip measurement.

| Player | Powered second contacts | Consecutive pairs | Powered hits | Later error ° | Restored error ° |
|---|---:|---:|---:|---:|---:|
| CL1296 original | 21 | 3 | 24 | 2.772 | 3.458 |
| CL1310 nearest flight lesson | 21 | 2 | 23 | 2.722 | 2.779 |
| Geometry alone | 20 | 4 | 24 | .423 | .337 |
| Separate online correction | 20 | 4 | 24 | 1.707 | 1.809 |

Against CL1310 both variants recovered 129603 and gained a pair on 129605. The online player lost 129613, geometry alone lost 129617. Total hits per room were 9/5/6/4 for both, 7/6/6/4 for CL1310 and 8/6/6/4 originally. Geometry alone added a sustained motion warning on 129625. Each method scored two hits over the four opening drops, missed activation on 129628 and left the four held controls inactive. Median one powered hit, longest two.

Across 23.13 matched seconds the online correction lowered rapid reversals from 2.03 to 1.69/s and median jerk per speed from 574 to 531/s² versus CL1296. Against CL1310 over 23.23 matched seconds, rapid reversals rose from 1.59 to 1.76/s and jerk per speed fell from 553 to 533/s². No evidence of a general scoring gain from learning the bias.

Run `python -m scripts.continual.native_batch grip_residual 0 1 2 3` and `python -m scripts.continual.grip_residual_score`. About 446 CPU s.
