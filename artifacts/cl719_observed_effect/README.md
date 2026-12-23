# CL719 · The height goal improved the second strike, but learning did not win

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/impact_receipt.cjs) · [Simulation](../../scripts/continual/impact_receipt.py) · [Audit](../../scripts/continual/impact_receipt_score.py) · [Results](results.json)

Every arm got the same frame timing assumptions as [CL718](../cl718_exposure_play/README.md) on **four fresh releases**, each run rigid and flexible. The two configurations of the external and wrist pair alternate by seed. All 48 trajectories triggered after release. Zero first contacts qualified as active. The updated variant reached all eight active seconds, including a borderline 50.2 mm/s. Its two gains in consecutive seconds and thirds over the original came from one seed. No incremental learning claim passed.

| Model | Active second | Active third | Both | Total active | Longest | Final pose close |
|---|---:|---:|---:|---:|---:|---:|
| Original CL718 | 5 | 1 | 1 | 6 | 2 | 8 |
| Measured motion and goal | 8 | 3 | 3 | 13 | 3 | 5 |
| Requested motion and goal | 8 | 3 | 3 | 12 | 3 | 5 |
| Frozen table response and goal | 7 | 3 | 3 | 12 | 4 | 7 |
| Constant response and goal | 8 | 3 | 3 | 12 | 3 | 5 |
| Sign-reversed update and goal | 7 | 2 | 2 | 11 | 3 | 6 |

**Height and recovery still conflict.** Median second and third rise with measured motion was 83 and 38 mm vs 65 and 30 mm original. Mean radial error over contacts two through four grew from 29 to 32 mm with missing contacts counted at the edge. Median measured multi-axis overlap during motion rose from 29% to 78%, but median speed also rose from 5.7 to 13.0°/s and reversals from 3.5 to 6. Jerk per speed fell from 661 to 565 s⁻². No smoothness or reset qualification.

## What the update can learn

After a visually inferred new flight, use the next estimated incoming speed as a proxy for the previous outgoing speed. Bring observed paddle speed and approach into the frame moving at the mean of incoming and outgoing velocities and update the table slope by regularized least squares. Estimate paddle speed using the public pitch and joint model on two encoder readings spanning the inferred deadline. Keep the original axial request until there is a label. The goal supplies a speed equivalent to 160 mm using the table acceleration prior. The magnitude is bounded at 0.45 m/s and the original joint limits still apply. This is an assisted speed representation with continuously revised joint outputs.

The [open-source juggling law](https://github.com/chouhananand/table-tennis-robot-sim/blob/main/tt/juggle_law.py) expresses the relationship with known restitution, while [CL448](../cl448_table_snapshot/README.md) estimates the reciprocal coefficient from table examples. The generic 0.8 control is equivalent to slope −1/9. [CL704](../cl704_optical_effect/README.md) used the requested motion. Neither the optical proxy nor the encoders isolate the tool response. There is no measured simulator contact in the policy.

All matched controls changed some write in all eight trajectories. Of 154 distinct revisions on the online arm, 127 were within the base response window and before stop. Of those 20 hit the clamp, vs 43 of 127 using requested motion. Repeated stored estimates are excluded. First labels measured 0–7.1 mm/s of arm contribution. The second label on the shortest histories came only 38–58 ms before contact three. Stop scalar adjustment and separate earlier optical acquisition from additional updates. Independent review by motor_review. No physical evidence.

Reproduce with the CL718 environment. About 147.01 Python CPU seconds excluding Node. The scorer alone verifies the saved motor and motion.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.impact_receipt "$k"
done
python -m scripts.continual.impact_receipt_score
```
