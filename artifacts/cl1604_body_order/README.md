# CL1604 · Changing only the first arm

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/body_order.py) · [Results](results.json.gz) · [Tests](../../tests/test_body_order.py)

**Earlier experience of the same arm improved prediction, with no gain in powered contacts.** After an intervening different arm it displaced one hit. The first-visit effect failed the registered test. No reason to promote this retrieval rule.

[CL1602](../cl1602_response_revisit/README.md) switched arm response on the same two attempts that reversed lateral release and primary spin. Cross both possible responses on every visit independently, giving eight orders per contact law and installation. Verify all seven prior variants on all 96 repeat cases. For each final arm hold both the last two arms and the sequence of six releases constant. Vary only whether the learner experienced that final arm on the first visit. Recalculate all subsequent movements and body updates. Keep initial references, nonpitch axes, camera measurements and active intervals inherited from the original trajectories. Fixed and local-only controls reproduced identical actions and outcomes within each pair.

Each cell compares experiencing the final arm first to initially experiencing the other arm. Each side includes the same 32 offers, with 28 activations, under the same two laws and repeated launch identities. Errors use all consecutive encoder changes, including holds, on each variant's own commands.

| Learner | Same middle, hits | Same middle, error ° | Different middle, hits | Different middle, error ° |
|---|---:|---:|---:|---:|
| Addressed | 24 / 24 | .0254 / .0273 | 23 / 24 | .0265 / .0331 |
| Pooled | 24 / 23 | .0216 / .0325 | 24 / 24 | .0291 / .0469 |
| Local | 23 / 23 | .0342 / .0342 | 23 / 23 | .0342 / .0342 |
| Frozen | 23 / 23 | .0554 / .0554 | 23 / 23 | .0554 / .0554 |
| Equal | 23 / 23 | .0262 / .0343 | 23 / 23 | .0330 / .0454 |
| Latest and local | 23 / 23 | .0289 / .0289 | 23 / 23 | .0359 / .0358 |
| Delete first visit | 24 / 23 | .0261 / .0260 | 24 / 24 | .0323 / .0322 |
| Latest alone | 25 / 25 | .0258 / .0259 | 25 / 25 | .0409 / .0413 |

All variants scored ten on the first offer of the final visit. The sole addressed loss was 155506 on the combined law. Pooled gained one on the same middle, which vanished on omitting installation 1. Pooled gained one and displaced one on the other middle. Removing first-visit records cannot undo changes those records caused to middle-visit commands. This explains why the delete control can still have a first-visit effect.

The strict latest control uses only the last completed activation whenever available and learns locally on the first. It scored two more than local in each final comparison. On the original alternating orders the two were 155515 constant and 155506 combined, the same two releases identified in [CL1603](../cl1603_revisit_credit/README.md). Across all eight orders and all visits, latest scored 328 vs 321 addressed and 316 local, with 54 vs 59 and 60 pairs. Final rapid measured turns were seven for addressed and local throughout, seven for latest when the middle arm was the same and six when it differed. Repeated starts make these differences weak evidence of generalization. No fresh or active-camera confirmation.

Run `python -m scripts.continual.body_order` with output absent. CPU 86.22 seconds.
