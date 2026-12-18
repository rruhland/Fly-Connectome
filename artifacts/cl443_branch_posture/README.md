# CL443 · Coarse preparation at legal credit preserved six low rescues and six prior wins

[Protocol](PROTOCOL.md) · [Native pilot](../../scripts/continual/branch_posture.py) · [Scorer](../../scripts/continual/branch_posture_score.py) · [Results](results.json) · [Tests](../../tests/test_branch_posture.py)

**Pass for assisted movement only.** The arm returned all twelve selected shots at nominal height and both 1 mm offsets. It received three bits of future information at legal credit and the successful movement reference from the time of the first inward observation. No player has learned these choices. The pilot establishes a physical opportunity under this assistance and gives no new game score.

## Matched interventions

[CL439](../cl439_intercept/README.md) adjusted retrieval along the incoming trajectory with a movement library that had no longitudinal key. [CL375](../cl375_drive_phase/README.md) achieved six stable low rescues through a different family of extended arm postures, with full target information starting at recovery. [CL377](../cl377_shared_preparation/README.md) deferred access to the successful references until the first inward camera packet, using one common preparation, and lost all six rescues plus the six hardest ordinary wins. [CL418](../cl418_continuation/README.md) recovered one of each with repeated practice.

Use those twelve cases on the original stand. Start moving toward CL377's common target at the original recovery signal. Upon receiving the previous legal award, choose a fixed preparation using the signs of pan and elbow and which side of −.75 rad the wrist roll lies on. These labels come from the successful reference five ticks before rounded arrival. The teacher chooses among eight possible postures, six represented here. The constants and shared starting target were informed by these development histories. On the recorded first inward tick, pursue the same reference as CL377, then track its final movement. The elbow bit selects an extended or folded posture family, including shoulder and wrist flexion.

| Preparation | Low contacts / 6 | Low legal / stable | Prior legal / stable | Lost wins | Median low contact y, m |
|---|---:|---:|---:|---:|---:|
| Original game | 3 | 0 / 0 | 6 / 6 | 0 | −1.610 |
| Common through first inward | 6 | 0 / 0 | 0 / 0 | 6 | −1.352 |
| Elbow family only, neutral pan and roll from common | 6 | 0 / 0 | 5 / 5 | 1 | −1.347 |
| All three bits | 6 | 6 / 6 | 6 / 6 | 0 | −1.395 |
| Flip the elbow family, keep pan and roll labels | 1 | 1 / 1 | 0 / 0 | 6 | −1.412 |

On the three low cases the original arm touched, the three-bit preparation moved actual contact toward the net by 214, 221 and 238 mm. Yet both common and elbow-only already made six low contacts farther forward on median. Early pan and roll information together enabled legal departures in this comparison. The pilot did not separate their individual contributions. The incorrect elbow family kept just one low rescue, on the shortest preparation window. Its failure on all six previous wins illustrates the risk of an incorrect prediction.

## Per-opportunity evidence

The window counts control ticks from receipt to first inward observation. The bits encode positive pan, extended elbow and roll above −.75, in that order. All three-bit contacts passed all three heights. Multiple references on one launch are dependent. The twelve rows cover nine launch IDs.

| Prior player | Launch | Leg | Prior result | Window | Bits | Contact y, m |
|---|---:|---:|---|---:|---|---:|
| Frozen | 3092 | 7 | Low loss | 36 | 110 | −1.392 |
| Center | 5777 | 3 | Low loss | 35 | 010 | −1.397 |
| Frozen | 15374 | 2 | Low loss | 35 | 011 | −1.388 |
| Center | 8648 | 2 | Low loss | 37 | 010 | −1.393 |
| Center | 10328 | 2 | Low loss | 33 | 110 | −1.432 |
| Center | 15710 | 1 | Low loss | 8 | 111 | −1.399 |
| Frozen | 3092 | 2 | Win | 11 | 001 | −1.685 |
| Frozen | 13000 | 2 | Win | 13 | 100 | −1.625 |
| Center | 11405 | 4 | Win | 11 | 001 | −1.671 |
| Center | 12247 | 3 | Win | 13 | 100 | −1.676 |
| Center | 15374 | 2 | Win | 24 | 100 | −1.631 |
| Center | 3092 | 2 | Win | 10 | 001 | −1.659 |

## Verification and limits

Reissued each game from serve to recovery. Restored the native checkpoint for each intervention and let the opponent act. All original event logs matched through the tested award or terminal event. All twelve common command histories and resulting events reproduced CL377 exactly. All four changed roles shared commands up to receipt. All 108 native branch runs including the shifted-height checks preserved the previous legal award, rival contact and incoming legal delivery exactly. No sampled clearance flag. The height perturbation was applied six controls before rounded arrival, after the incoming bounce and before contact. Tests reconstruct the teacher bits, trigger times and every command including stress runs.

These twelve opportunities were selected using prior successes and failures. The earlier logs supplied camera timing, and the changed arm did not regenerate visual decisions. The three bits are perfectly informative about which cases need the low family by construction on this panel. Neither their predictability from public observations nor the ability to produce the subsequent strike from those observations has been demonstrated. Keep those two requirements separate before paying for live games. No online learning, unassisted controller or hardware claim.

Two workers used 209.88 CPU seconds, 141.83 seconds elapsed in the batch. CPU excludes the compiler and scoring. Run in the CL161 environment from the repository root.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.native_batch branch_posture 0 1
.venv/bin/python -m scripts.continual.branch_posture_score
.venv/bin/python -m pytest -q tests/test_branch_posture.py
```
