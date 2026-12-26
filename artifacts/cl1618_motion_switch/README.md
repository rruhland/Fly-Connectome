# CL1618 · Five encoder intervals identified the returning arm. One release changed the score.

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/motion_switch.py) · [Paired audit](../../scripts/continual/motion_switch_score.py) · [Tests](../../tests/test_motion_switch.py) · [Trajectories](results.json.gz) · [Audit](audit.json) · [Checksums](files.sha256)

**Reject general use.** On the first active attempt back, both players retrieved an earlier movement from the returning response in 48 of 48 comparisons. Access to older movements added two powered hits on the capped player and none on the feedback player. Both gains were pairs on the same release. Changing the earlier response to a third one cost two pairs and one pair, respectively, against the same short memory control.

## What changed

Each of four setups supplied six archived offers under each of two laws. We reused the [CL1614](../cl1614_transfer_filter/PROTOCOL.md) response shapes derived from a prior public fit, with delayed and rotated variants. Each shape preserved the original held pose gains. We tested all 27 orders of three two-offer visits with both practiced readouts. Shapes changed only between offers. The evaluator branched on assignments. The players saw the normal observations, including their own quantized pitch movements. No player saw the response identity, change schedule, seed or future labels. Camera inputs, activation and expiry, preparation, nominal perturbation sign and other axes stayed on the archived history. These are counterfactual actuator tests on repeated simulated conditions. There was no new visual feedback, hardware test or policy fitting.

The short and full banks both started with the last active movement model and updated during play. After five measured intervals, short could choose that model or the broad prior. Full could also choose any older movement. Each candidate predicted the **same** first five intervals before learning from each one. Selection minimized summed absolute errors clipped at four encoder counts per joint per interval. The winner processed the already issued commands and actual receipts. The simulator checked the reconstructed command and measurement prefix exactly. Each completed activation added one independent estimate trained from broad on its own commands and encoder response including settling. Silent offers left the bank alone. The restricted branch took the short choice on full's own prefix and history and never taught a subsequent movement.

All eight [CL1615](../cl1615_recent_motion/PROTOCOL.md) controls reproduced their constant-arm pitch commands and scores on all 288 player-offers. Broad and generic accumulate observations from different starting models. Recent carries only the last activation and reset updates from scratch each time. Snapshot, latest, first and fixed hold coefficients throughout each offer, using all earlier activations, the last, the first or none. Current encoder feedback remains available.

## The returning response

The primary comparison uses the final two offers of A–B–A with A and B different. Each player had 96 such offers, including 12 silent ones. There were 48 first active returns and 36 further activations. A hit requires lift above 50 mm/s at impact before expiry and a subsequent rise of at least 45 mm. Count consecutive qualifying impacts from the second contact. A pair is a release reaching two powered hits. No player reached three. Table cells give hits / pairs.

| Controller | Capped returns | Feedback returns | Capped all final visits | Feedback all final visits |
|---|---:|---:|---:|---:|
| Full | **66 / 12** | **64 / 11** | 288 / 45 | 290 / 50 |
| Short | 64 / 10 | 64 / 11 | 288 / 45 | 291 / 51 |
| Restricted on full's history | 64 / 10 | 64 / 11 | 288 / 45 | 291 / 51 |
| Recent | 64 / 10 | 64 / 11 | 288 / 45 | 291 / 51 |
| Broad | 65 / 10 | 65 / 11 | 279 / 40 | 272 / 45 |
| Reset | 62 / 12 | 62 / 12 | 279 / 54 | 279 / 54 |
| Generic | 63 / 9 | 65 / 11 | 276 / 38 | 272 / 45 |
| Snapshot | 65 / 10 | 65 / 11 | 275 / 40 | 269 / 43 |
| Latest | 62 / 9 | 62 / 10 | 281 / 42 | 284 / 47 |
| First | 64 / 10 | 64 / 10 | 252 / 36 | 240 / 33 |
| Fixed | 50 / 12 | 50 / 12 | 225 / 54 | 225 / 54 |

Full gained two hits and lost zero against short on capped returns. Removing setup 0 erased the advantage. Feedback tied on every return. Against broad, full gained three and lost two hits on capped and gained one and lost two on feedback. For each, it gained one previously unsuccessful offer and displaced two earlier successes. The full bank chose an older estimate in 67 and 68 of the 84 active cases, changing the restricted commands on 56 and 58. The strict two-player and leave-one-setup-out criteria failed.

| Exposure | Capped full | Capped short | Feedback full | Feedback short |
|---|---:|---:|---:|---:|
| Initial offer, 24 unique setup/law/shape combinations | 19 / 5 | 19 / 5 | 18 / 5 | 18 / 5 |
| First activation after the middle change, 48 | 29 / 4 | 29 / 4 | 25 / 4 | 25 / 4 |
| First **offer** on return, 48 | 30 / 6 | 28 / 4 | 28 / 5 | 28 / 5 |
| Second offer on return, 48 | 36 / 6 | 36 / 6 | 36 / 6 | 36 / 6 |
| First **activation** on return, 48 | 30 / 6 | 28 / 4 | 28 / 5 | 28 / 5 |
| First activation after any final change, 144 | 83 / 11 | 83 / 11 | 83 / 14 | 84 / 15 |

These windows overlap. Reset got 90 / 18 on the first activation after any final change on each player. On all 432 final offers per player, including repeats without change, full gained 18 and lost nine powered hits vs reset on capped, gained 18 and lost seven on feedback. It reached an initial powered hit on 18 more releases with zero displaced on capped and 18 more with three displaced on feedback. Both had fewer pairs than reset.

## Credit on the same launches

All 432 final offers per player matched in score across short, recent and the restricted branch on full's own history. The only differences from full came on 155505 under the combined contact law. All were switches between one hit and a pair.

| Earlier → middle → final | Capped full vs restricted | Feedback full vs restricted |
|---|---:|---:|
| Delay → Desk → Delay | 2 vs 1 | tie |
| Rotate → Desk → Rotate | 2 vs 1 | tie |
| Desk → Delay → Rotate | 1 vs 2 | tie |
| Desk → Rotate → Delay | 1 vs 2 | 1 vs 2 |

Reset and fixed already paired the two capped gains. On first encounters with the third response, C–B–A, full scored 62 / 8 and 63 / 10 against 64 / 10 and 64 / 11 for short. Changing just the initial response assignment from C to A therefore gave full four hits and one hit. That comparison allows earlier actions and intervening lessons to differ. First-only gained 13 and lost one on capped and gained 16 and lost none on feedback in the same assignment comparison, but tied recent on returning hits and fell to 52 and 48 on the third response. A large difference between familiar and unfamiliar cases can reflect poor play on the latter.

## Prediction and movement

In a descriptive follow-up the audit recreated the selected models from recorded simulation commands and checked the chooser. It then predicted each remaining active encoder change **before** updating, on full's same movement. Errors average the three joint absolute errors and intervals within each activation, then weight activations equally. On the first active return the full model's mean error was .0696° vs .1165° restricted and .1347° recent for capped, .0688° vs .1173° and .1354° for feedback. All 48 selections on each player came from the earlier matching response. On the first encounter with a third response no matching record existed. Similarity among the available models gave no guarantee of a useful action.

The table gives rapid measured turns across all axes and peak travel over the 500 ms after expiry on the 84 active returns. The commanded hold cannot establish safety.

| Player | Full | Short | Recent | Broad | Reset |
|---|---:|---:|---:|---:|---:|
| Capped | 25 / 4.017° | 24 / 4.011° | 24 / 4.011° | 29 / 3.660° | 20 / 3.765° |
| Feedback | 26 / 4.076° | 28 / 4.034° | 27 / 4.034° | 30 / 3.695° | 22 / 3.844° |

## Reproduction

The simulation and audit recorded 71.25 and 10.02 CPU seconds respectively. Six tests passed, including a recheck of acceleration bounds and all-axis settling on distinct active motions. Both write new files exclusively. Use a working copy without their generated results to regenerate. The tests read the saved results directly.

```sh
python -m scripts.continual.motion_switch
python -m scripts.continual.motion_switch_score
python -m pytest -q tests/test_motion_switch.py
```
