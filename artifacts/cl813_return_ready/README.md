# CL813 · Five near-Ready readings can still hide several millimetres of motion

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/return_ready.cjs) · [Evaluation](../../scripts/continual/return_ready.py) · [Results](results.json) · [Tests](../../tests/test_return_ready.py)

**The encoders could look settled while the paddle kept moving.** In 24 separate supervised returns after [CL807](../cl807_scene_ready/README.md) strongest-match trials, the coordinated controller got back within .35° on all five axes for five consecutive reads by one second every time. All remained there through 1.5 seconds. At the first qualifying five reads, seven still moved more than 1 mm over the following 100 ms. The [CL808](../cl808_return_motion/README.md) peak-speed reduction replicated, but the reduction in median raw jerk did not. Keep the movement limits as simulation baselines only.

The 40 drops supplied 24 ended and stopped, eight open, seven missed and one ended with permission still active. Also four held descents. Replay the actual preparation and trajectory to the separate, assumed empty-space Ready request. Preserve flex, position, previous commands, lag and disturbances. Compare direct return, coordinated and the same taper applied independently per joint. All use a maximum target change of two counts per exchange.

| 24 cases per condition | Stable at 1 s | Median five-read time ms | Peak °/s | RMS jerk °/s³ | Jerk / speed s⁻² | Reversals | Face path after last write mm |
|---|---:|---:|---:|---:|---:|---:|---:|
| Direct | 24 | 350 | 8.46 | 551 | 799 | 15 | 4.85 |
| Coordinated | 24 | 383 | 5.67 | 656 | 609 | 13 | 3.62 |
| Separate taper | 24 | 383 | 7.63 | 544 | 648 | 18 | 3.46 |

Motion columns are medians except for total reversals. Use the same 1.5 s window, all complete joint differences and per-trial normalization. The paddle center follows the dense mechanical trajectory, including flex. Against direct the coordinated return reduced peak speed 22 times with two ties and shortened post-write face travel 20 times with two losses. Its raw jerk was lower in 13 and higher in nine. The per-trial jerk/speed ratio improved in nine and worsened in 13. Against independent taper that ratio improved in two and worsened in 15. Medians across policies can reverse paired conclusions. There is no reliable evidence of a rate-independent smoothness advantage.

## Declaring Ready

Evaluate the first qualifying declaration by one second using public measurements only. Near means five consecutive readings within .35° per joint. Quiet additionally requires the last five issued targets to equal the prepared reference, all five readings within one encoder count and at most a one-count change between consecutive readings in that window. Compare the fixed one-second deadline. For the next 100 ms, flag maximum displacement from the starting face center above 1 mm or speed above .05 m/s at any of 66 simulated substeps. These diagnostic scales establish no safety limit.

| Flagged / declared | Near | Quiet | Full second |
|---|---:|---:|---:|
| Direct | 6 / 24 | 3 / 24 | 0 / 24 |
| Coordinated | 7 / 24 | 2 / 22 | 0 / 24 |
| Separate taper | 6 / 24 | 3 / 22 | 0 / 24 |

Maximum subsequent displacement at the first near reading was 4.03 mm direct and 2.98 mm coordinated. Even the stricter check allowed 1.25 mm coordinated. At the fixed second all three stayed under .36 mm and .006 m/s for the next 100 ms on these histories. This timing is specific to these bounded returns and modeled mechanics. Do not infer that a real arm stops on the same schedule. A new clearance request is required separately in this assisted test. [CL814](../cl814_second_drop/README.md) examines a follow-up offer.

About 19.61 Python CPU seconds excluding Node. Use the CL775 environment and CL807 archives.

```sh
python -m scripts.continual.return_ready
python -m pytest -q tests/test_return_ready.py
```
