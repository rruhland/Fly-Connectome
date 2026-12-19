# CL621 · Recognize a returning joint response before three encoders report

[Protocol](PROTOCOL.md) · [Memory and native trial](../../scripts/continual/joint_recall.py) · [Verifier](../../scripts/continual/joint_recall_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drive_rally.py)

The independent drive_assessment review proposed a paired test of memory for an earlier context after the same intervening experience. Primary designed the inference and counterbalancing, implemented and verified the experiments. Compare recognizing a familiar set of joint responses to carrying only the last scalar estimate in [CL620](../cl620_drive_rally/README.md).

Each of four independent streams observed three practice openings from CL510. Under A and C, pan and roll gains were both .65 or both 1.35. Shoulder, elbow and wrist flex alternated stronger and weaker gains, counterbalanced across workers. The third setting B was nominal. Each experience stores the likelihood over command gains per joint from the encoder history. All 12 practice attempts won. Writing does not depend on winning, but this set cannot establish recall from training failures.

During each test, marginalize over the three stored responses and an independent prior. Update this mixture as encoder evidence arrives. Once the common four-command prefix ends, only pan and roll report for eight writes. Compare the estimated middle joints before any of their measurements can enter, checking that substituting arbitrary hidden readings reproduces every action. Also swap the middle-axis associations between A and C. In separate branches keep only A and B or only C and B. Both branches see every case. Only the analysis uses identity to compare prior matching vs other experience. B is the identical physical attempt for both. The memory stores a set, so this measures retention through one additional write, without recency effects or further test learning.

| Response on 48 other opening shots | Familiar legal | Error at write eight | Recombined legal | Error at write eight |
|---|---:|---:|---:|---:|
| Uncompensated | 33 | .350 | 33 | .350 |
| Estimate each joint independently | 42 | .350 | 42 | .350 |
| Recall A, C and B | 44 | .058 | 41 | .642 |
| Swap middle-axis associations | 41 | .644 | 43 | .056 |
| History matching visible axes then B | 44 | .058 | 44 | .642 |
| Other history then B | 42 | .357 | 39 | .347 |
| Informed | 44 | 0 | 41 | 0 |

**The delayed-feedback pilot passed narrowly.** On familiar configurations, recall saved three and displaced one vs independent. It gained one on each roster. Average absolute gain error fell from .350 to .262, .120 and .058 at writes 1, 2, 4 and 8 respectively. With the same visible gains but the other combination on the hidden axes, recall lost one net win vs independent. It predicted the wrong response with increasing confidence. The original unaltered arm earned 43. Differences between histories in the recombination trials illustrate why early prediction alone cannot stand in for legal returns.

These are matched attempts using the assisted CL486 nominal skill with a known starting reference. Every attempt used native encoder feedback and an independent delivered-command replay. No full games. Over 4,007 recall updates median, p99 and peak were .118, 2.66 and 8.13 ms before adding base policy, sensing and transport. [CL622](../cl622_visible_recall/README.md) tests the same memory with immediate feedback.

Under CL510 settings run `python -m scripts.continual.native_batch joint_recall 0 1 2 3` then `python -m scripts.continual.joint_recall_score`. Recorded CPU time 118.44 s.
