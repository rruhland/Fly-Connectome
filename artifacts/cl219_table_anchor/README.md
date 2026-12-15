# CL219 · Carrying the table calibration into an unfamiliar drop

[Plan](PROTOCOL.md) · [Motor and evidence](../../scripts/continual/table_anchor.py) · [Evaluation](../../scripts/continual/table_anchor_score.py) · [Results](results.json)

**All 16 changed-interface first drops stayed active for two seconds with the table estimate.** Without adapting the scale, 13 did. Peak speed, the known reset position and adjusting during the first drop also reached 16. The predeclared transfer test failed. Median first-flight drift improved by only 4.6 and 1.5 mm on the two panels against a target of 10 mm. Active counts rose by one and two against a target of two each. A gain on these simulated drops does not establish reliable real transfer.

## What the learner saw

One uncorrected table attempt on a changed wrist coordinate system supplied four encoder changes to [CL216](../cl216_first_motion/README.md)'s body model. The selected scale mapped subsequent joint observations and commands. All methods had the same [CL197](../cl197_mapping_drop/README.md) image-to-roll relation acquired in separate table practice. That memory used the 11 additional table outcomes and a single release image to estimate how the new racket sat in the jaws. The bounce motion was designed earlier and frozen. No bounce training. The only drop camera was a simulated gripper-mounted wrist RGB view.

The tests used eight tool twists, two new simultaneous changes to gravity, masses, actuator gain, delay, drag, friction and damping, and the .75 and 1.25 wrist interfaces. The 16 changed and eight unchanged drops had different seeds. The table prefix and revisit are historical native branches on different launches. Each task began from its own initial posture. These are matched task switches in software, with no continuous physical transition.

| Changed settings | Scale correct /16 | Median drift mm | Verified flights | Active /16 |
|---|---:|---:|---:|---:|
| No scale adjustment | 0 | 23.0 | 72 | 13 |
| One training example | 8 | 23.0 | 80 | 14 |
| Capped pursuit | 4 | 25.9 | 68 | 11 |
| Peak speed on table | 10 | 22.7 | 84 | 16 |
| Table estimate | 15 | 20.2 | 85 | 16 |
| Write on table success only | 7 | 22.9 | 74 | 14 |
| Write on table fault only | 8 | 21.1 | 83 | 15 |
| Estimate during drop | 10 | 21.5 | 84 | 16 |
| Known reset angle | 16 | 20.2 | 86 | 16 |
| Reverse inferred change | 0 | 30.6 | 50 | 5 |
| Interface switches again | 0 | 27.9 | 55 | 7 |

The table estimate retained every original survival and added three, all on the higher scale. Seven of the 16 preceding table attempts were legal. The full method missed the ball in 83 of 1,920 images. All methods above earned at least one apex on every changed drop. Counts are censored at 120 controls. On unchanged settings the table estimate and original each earned 43 flights, median 19.4 mm and 8/8 active.

## Negative transfer and retention

When the prior table attempt used the opposite scale, carrying that estimate lost six survivals vs leaving the scale alone and added none. This matters if calibration changes with a tool or computer.

On one subsequent different table launch per changed sequence, retaining the estimate and overwriting it with the inferred drop setting each earned 10/16 legal and 8/16 stable with no displaced legal wins between them. Original unadjusted scored 11 and 8, with two gained and one lost vs retaining. On unchanged sequences, keeping scored 2/8 legal, overwriting 3/8 and original 2/8. Retention was weakly tested and no net table gain is established. Stop these calibration variants.

## Verification

84 distinct runs, 371.61 worker CPU seconds including scoring. Commands were regenerated from recorded public readings and native actions were replayed in a second world with simultaneous contact checks. Simulations starting with no adjustment share the original trajectory if no correction is selected. For the during-drop alternative a change after five commands rebuilds the original motor from the same observed history. No practice on that release. Use the CL197 environment, `python -m scripts.continual.table_anchor SLOT` for slots 0 through 3, then `python -m scripts.continual.table_anchor_score`.
