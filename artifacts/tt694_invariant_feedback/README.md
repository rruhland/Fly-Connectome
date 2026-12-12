# Learn the strength of joint feedback without changing the teaching equations

**Three net gains, short of six required.** On the 620 TT678 arrivals the carried policy rescued ten and spoiled seven, with no improvement in the number of deep central placements. Stop before further transfer trials.

| Policy before each batch | Legal / 620 | Gains | Losses | Estimated good setups |
|---|---:|---:|---:|---:|
| Fixed TT655 | 510 | 0 | 0 | 338 |
| Learned feedback | 513 | 10 | 7 | 338 |
| Random signs on the same contrasts | 506 | 8 | 12 | 352 |

A locally affine readout on the optical observation predicts the demonstrated rates and corresponding body states together. For any fixed gain, the joint command is the predicted rate plus the gain times predicted minus current body state, clipped at the actuator. This preserves the teaching command when both predictions equal the demonstration and the measured body matches it. It does not guarantee accurate predictions. Using TT655's gain reproduced all 620 earlier TT679 labels and losses.

Adjust six log multipliers, one per angle, measured increment and reference lag for the first three joints and last two separately. For each batch of three parent games measure four opposite pairs of policy changes shared by the whole batch. Learn from paired reward differences, favoring legality with partial credit for placement and lower cost. The control follows the same measured contrasts with randomized signs. The comparison uses the center before the current batch's update. This is repeated nominal training on archived observations under TT655's earlier exposure to TT573. It is not a live streak. Grading and updating took 75.8 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Updates](practice.json.gz) · [Implementation](../../scripts/experimental/tt694_invariant_feedback.py)

```bash
python -m scripts.experimental.tt694_invariant_feedback design
python -m scripts.experimental.tt694_invariant_feedback run
```
