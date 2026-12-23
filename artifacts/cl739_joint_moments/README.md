# CL739 · Joint feedback helps hold a rally but loses the opening

[Protocol](PROTOCOL.md) · [Direct motor](../../scripts/continual/joint_moments.cjs) · [Simulation](../../scripts/continual/joint_moments.py) · [Scorer](../../scripts/continual/joint_moments_score.py) · [Results](results.json) · [Late action audit](authority.json)

**Retain the within-drop comparison. Reject the controller.** Eight fresh releases, each repeated on both blade models. The online version had seven runs active from second through fourth vs four frozen and one with command and sensor axes mismatched. It displaced no such runs compared with either control. Removing its best release leaves gains of one and four. Against the previous controller the net gain of two vanishes on removing the best release. It lost four previously successful second hits, all on releases 73906 and 73908 under the slower camera setting.

| Controller | Active second | Pairs | Through fourth, rigid / flexible | All active | Best consecutive | Near ready | Reversals | Jerk / speed, s⁻² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CL736 early | 14 | 10 | 4 / 1 | 29 | 3 | 6 | 13 | 703 |
| Online | 10 | 8 | 5 / 2 | 29 | 4 | 2 | 16.5 | 686 |
| Frozen motion | 8 | 6 | 4 / 0 | 21 | 4 | 2 | 20.5 | 735 |
| Rotated encoder updates | 7 | 6 | 1 / 0 | 19 | 3 | 4 | 15 | 755 |

All four missed 73902 on both blades. Every offer is included. This is a drop-only comparison with no new waiting or false activation panel. No movement before authorization. Median permission was 167 ms. Median first issued change moved from 233 to 167 ms and actual movement past .17° from 467 to 367 ms. Fourth mean radius with 76 mm charged for a miss improved from 47.6 to 19.6 mm. Mean fourth rise including zeros improved from 46.8 to 61.5 mm, still far below the goal of 160 mm. Joint readings cover all five axes at 30 Hz. The last five readings must each be within .35° for the near-ready score. Reversals use the CL712 3°/s threshold.

## What is learned

A separate recursive least squares fit for each of the three pitch joints learns the velocity response over eight observed intervals. The prior assigns weights 0, .25, .5, .25, then zeros. At every authorized read, estimate how much of the measured movement will continue from commands already issued. Use the remaining time and the response weights to project the covariance of total pitch and vertical velocity under independent command changes. Condition the current increment on the two requested outcomes through a two-by-two regression. Issue only that increment subject to CL736 limits. This direct readout has no access to [CL737](../cl737_crossing_room/README.md) solutions, timing, response gains or compliance.

The three new variants share the same optical and effort updates. Freezing stops only the new encoder fit. Rotating pairs each command with a different joint's measured change. Upstream CL735 retains the supplied .8 opening assumption, table motion prior, goal, CL732 drift and nominal body and camera assumptions. Pan, roll and the pitch proposal before the opening forecast still use the prior table motor. Its internal reference continues in parallel once the coupled readout replaces pitch, and its execution history gets the bounded receipts. This is a partial replacement. It has no training on desk drops or carried memory across attempts. The comparison with early includes the drift and direction changes. Each release is sampled once per blade. Direction of the CL729 perturbation flips after four releases, with the response permutation switched in blocks of two.

## Why the motion screen matters

A [retrospective audit](../../scripts/continual/write_authority.py) found requests above the readout's own generous lift ceiling on 325/427 online reads, relaxing pitch and pose bounds. At least one pitch increment clipped on 312. Among the 51 readouts less than 32 ms before the next actual contact, 50 took a maximum eight-count step and 21 reversed at least one pitch joint by two counts or more on both sides of the reversal. The nominal pitch response cannot arrive in that time. There were no new perturbation onsets in those reads. Continuing motion from earlier commands still matters. This timing is specific to the simulator. The audit uses evaluator timestamps and does not change actions. Independent inspection by transfer_check.

## Reproduce

CL711 Python environment with Node 24 and the pinned public Git object. About 202.89 Python CPU seconds excluding Node for the fresh offers. The score replays each observation and action and independently checks the collision sequence. The optional readout injection hook for CL741 preserved the original trace replay.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.joint_moments "$k"
done
python -m scripts.continual.joint_moments_score
python -m scripts.continual.write_authority
python -m pytest -q tests/test_joint_moments.py tests/test_write_authority.py
```
