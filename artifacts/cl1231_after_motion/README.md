# CL1231 · Is the fourth strike learned or residual motion?

[Protocol](PROTOCOL.md) · [Examples and simulation](../../scripts/continual/after_motion.py) · [Controller](../../scripts/continual/after_motion.cjs) · [Verification](../../scripts/continual/after_motion_score.py) · [Results](results.json) · [Tests](../../tests/test_after_motion.py)

**Three powered fourth contacts, all in one installation.** Two happened with the same pitch reference from the third contact to the fourth. Motion that continues after a command can make a bounce look like an effective new action. The arm does not have to move deliberately again. This matters for transfer to the real arm, where oscillation and damping can differ.

Use the [CL1229](../cl1229_movement_field/README.md) recent player and change only the pitch readout while approaching a predicted fourth hit. Compare using a new local fit for this approach, holding the previous reference and applying the third approach fit again. Each role learns continuously from its own receipts, so later preparations and earlier hits on subsequent drops can differ. The new fit uses 349 [CL1228](../cl1228_motion_lessons/README.md) training examples of which 60 came from triples. Only 11 examples have any nonzero pitch change. Weights 1 for triples, .2 for pairs and .025 otherwise. No outcome labels enter the player.

| Player over 32 releases | Powered second | Through third | Through fourth | All powered | Edge endings |
|---|---:|---:|---:|---:|---:|
| CL1227 carry | 29 | 8 | 2 | 40 | 11 |
| CL1229 recent | 30 | 15 | 0 | 45 | 23 |
| Learn fourth approach | 30 | 14 | 2 | 46 | 29 |
| Leave pitch command alone | 30 | 14 | 2 | 46 | 29 |
| Reuse third approach | 30 | 15 | 3 | 48 | 29 |

All issued commands under the new fit matched the unchanged pitch control on the four histories. Both reached 67 and 63 mm/s on 122710 and 122716, with no pitch reference travel between hits. Reusing the third approach reached 74 mm/s with 18 counts of mean travel per pitch joint on 122710. It also reached 65 and 60 mm/s with zero travel on 122711 and 122716. All 15 earlier CL1229 pairs were preserved. Matched rapid turns fell from 2.32 to 2.14 per second and jerk normalized by speed from 591 to 569 per second squared. Median remained one, best three. All three new roles incurred a blade movement flag during preparation for 122722, with 1.16 mm of travel over 100 ms. They lost CL1227's triple there. No promotion.

**Direction and travel differ by failure.** At the third hit, eight CL1229 pairs that made a fourth touch had a median of zero command counts left in the lift direction. Seven that missed the fourth had six. Their median absolute sideways launch speed was 323 vs 119 mm/s on the touches. Absolute pitch offset relative to the starting reference was 2.55 vs 1.10 degrees. This is an association on a small set. Quantities use the last command and encoder at or before the third contact, and simulated outgoing velocity for scoring only.

Run `python -m scripts.continual.after_motion extract`, `python -m scripts.continual.native_batch after_motion 0 1 2 3` and `python -m scripts.continual.after_motion_score`. Python CPU 1.93 s extraction, 487.47 s generation and 177.44 s verification, excluding Node.
