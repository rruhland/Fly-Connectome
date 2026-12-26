# CL1249 · Recognizing a changed arm was easier than using it

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/arm_cycle.cjs) · [Plant](../../scripts/continual/cycle_actuator.cjs) · [Simulation](../../scripts/continual/arm_cycle.py) · [Verification](../../scripts/continual/arm_cycle_score.py) · [Tests](../../tests/test_arm_cycle.py) · [Results](results.json)

Reuse the four CL1238 rooms with their varying release, rebound, paddle angle, drift and camera conditions. During the holds before drops four and seven smoothly exchange and restore the shoulder and elbow response curves, including delay and static gain. Preserve prior commands and oscillations. This deliberately large simulated change coincides with a remount. It is not a measured parameter change on the real arm.

Choose among the [seven CL1246 signatures](../cl1246_response_match/README.md) using the same initial calibration. Fresh and recall make a new choice from each ordinary preparation using three-step travel errors. Recall also carries probabilities with a 20% uniform mixture. Both keep learned weights and uncertainty separately and replay the preparation once on the selected fit. Single keeps updating its first choice. Startup freezes the same fit after the first preparation. No extra probe or privileged response label. Optical learning continues throughout. Independently checked choices, dense fits, body convolution, logged actions and collisions. Reproducing exact numerical ties required ordering integer keys as JavaScript does in the verifier.

| Policy | Correct order / 32 | Powered second | Through third | Through fourth | Powered hits | Median | Pairs on change / restoration out of 4 each |
|---|---:|---:|---:|---:|---:|---:|---:|
| Startup | 20 | 26 | 14 | 1 | 43 | 1 | 1 / 3 |
| Single | 20 | 29 | 17 | 2 | 49 | 2 | 1 / 4 |
| Fresh | 29 | 29 | 15 | 1 | 47 | 1 | 0 / 2 |
| Recall | 32 | 29 | 14 | 3 | 48 | 1 | 0 / 2 |

Order counts refer to the selected source, even when its weights later change. First passive touches earn nothing. All policies missed one start, left all four held offers alone and had no sustained preparation warnings. Best run four each. Single gained three seconds, three net pairs and six hits vs startup. One pair and four hits remained outside the best room. It lost one prior pair and one triple. Matched rapid turns fell from 3.66 to 2.48/s and jerk per speed from 753 to 667/s². Fresh raised rapid turns 24% vs single. No promotion.

The two transition holds had mean summed measured travel of .75° and 1.20° under single across five joints and ten intervals, with largest individual changes .10° and .26°. [CL1252](../cl1252_changed_travel/README.md) separates ordinary residual movement and examines the much more accurate travel forecasts of recall. No physical safety inference.

Run `python -m scripts.continual.native_batch arm_cycle 0 1 2 3` and `python -m scripts.continual.arm_cycle_score`. Python CPU 755.91 s generation and 244.84 s successful verification excluding Node and the interrupted audit.
