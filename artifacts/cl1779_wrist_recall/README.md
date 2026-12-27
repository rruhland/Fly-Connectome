# CL1779 · Returning to a familiar camera and racket

**The arm recalled its calibration in all three simulated setups. It earned the same 24 powered lifts and 27 consecutive rises as deleting those lessons or turning the extra correction off.** Keep the existing player. The improvement in alignment on the first drop back depended on one setup. Quick turns increased.

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/wrist_recall.py) · [Simulations](../../scripts/continual/wrist_recall_play.py) · [Replay](../../scripts/continual/wrist_recall_verify.py) · [Scoring](../../scripts/continual/wrist_recall_score.py) · [Results](results.json) · [Tests](../../tests/test_wrist_recall.py) · [Hashes](files.sha256)

![Alignment on the two restored drops and changes in rises under the same release distribution](restoration.svg)

## What is shared

Each simulated arm moved continuously through six drops and an unlaunched hold per player. After two drops the gripped tool, wrist mounting and arm response change. After two more they return. Each player receives its own rendered observations, including altered outcomes of its earlier movements. All have prior bounce practice and the same live encoder updates and direct joint controller. No new probing, task switch, table qualification, device access or deployment change.

[CL999](../cl999_retrieve_view/README.md) selected a previous optical measurement by appearance. [CL1747](../cl1747_posture_evidence/README.md) learned a single wrist bias. Here **only the wrist bias depends on the appearance**. The estimate of gravity from ball trajectories and the measured response to preparation commands remain shared across views. A completed drop contributes the difference between the side view's blade angle, encoder pitch and the original wrist estimate. Missing evidence stays missing. At the next preparation, retrieve biases within one unit of the current six-component wrist descriptor after scaling by [CL1417](../cl1417_wrist_prior/README.md). Combine their median with the gravity and response estimates. Keep the existing limits of .8° change per preparation and ±1.5° total correction. The update receives no setup label, phase, contact or hidden angle.

## Whole histories

Prior omits the correction. Pool combines all wrist biases. Delete clears them on an unmatched new view. Recall keeps them. Delete and Recall first issued different commands in preparations 5, 6 and 5 on arms 1, 2 and 3 respectively, counting from one. On the first restored drop Recall selected both original lessons on all three arms. Delete selected none.

| Player | Tilt after one drop | First changed | First restored | Both restored | Rises | Powers 45 / 50 mm | Reach 1 / 2 / 3 powers | Rapid turns measured / issued |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Prior | .879° | .788° | .615° | .703° | 27 | 24 / 23 | 17 / 6 / 1 | 13 / 15 |
| Pool | .498° | .612° | .527° | .425° | 26 | 23 / 22 | 17 / 5 / 1 | 18 / 22 |
| Recall | .498° | .788° | .264° | .263° | 27 | 24 / 23 | 17 / 6 / 1 | 17 / 23 |
| Delete | .498° | .788° | .615° | .600° | 27 | 24 / 23 | 17 / 6 / 1 | 14 / 18 |

Tilt is the mean absolute sum of simulated grip angle and final measured encoder pitch. On arm 3 the first restored tilt fell from 1.483° with deletion to .341° with recall. On the other two it increased from .087° to .176° and tied at .274°. Over all six restored drops, the magnitude of the first physical sideways departure increased from 41.9 to 53.7 mm/s. A level preparation can still send the ball off center.

Count consecutive ≥45 mm rises starting at the second contact before expiry. Powered lifts also require upward paddle speed above 50 mm/s. All first drops earned one power. On all nine .62 releases, every player earned exactly one power and one rise. On .78 the prior, recall and deletion players each earned 15 powers and 18 rises. These three tied on **every** drop at both powered heights and on consecutive rises. Their physical depth counts through 1, 2, 3 rises were 17, 7, 3. Median one for both scores. No fours or eights. All activated on all 18 releases. Everyone stopped before the scoring opportunity on 177912. All 12 holds stayed inactive.

Pool lost the pair on 177914. Here Recall requested −.166° after +.8° on the preceding drop. The allowed step left exactly zero, the same as deletion. Recall and Delete issued identical commands through this release and each earned two powers. The lost pair under Pool gives no evidence that keeping old lessons was essential.

Across 18 matched active windows, median measured speed was 19.18°/s prior and 19.19°/s recall. Median jerk per speed increased from 431 to 455 s⁻² measured and 517 to 534 s⁻² issued. Both peaked at 2.81° travel over 16 held receipts after expiry. Two prior and three recall stops required simulated extension to complete that interval.

## Two follow-up checks

- [Same preparations](DELIVERY.md) · [Code](../../scripts/continual/wrist_recall_delivery.py) · [Actuator](../../scripts/continual/wrist_recall_delivery.cjs) · [Results](delivery.json). Start from each actual Recall history immediately before each restored preparation. Using distant wrist lessons changed four of six movements and increased tilt from .263° to .586°. Removing shared evidence about gravity and body response changed three and increased tilt to .293°. Pooling wrist lessons also gave .293°. On eight earlier [CL1749](../cl1749_remount_response/README.md) preparations with the wrist mounting fixed, pooling gave .290° vs .383° for retrieval. These are single preparations with the previous adjustment held fixed. The different panels do not isolate camera movement as the cause.
- [Release sensitivity](SENSITIVITY.md) · [Code](../../scripts/continual/wrist_recall_margin.py) · [Results](margin.json.gz) · [Chart](../../scripts/continual/wrist_recall_plot.py). With movements held fixed, sum each drop's minimum over 13 arrival shifts within ±10 ms. Prior, Pool, Recall and Delete earned 22, 22, 23 and 23 powers and 24, 24, 25 and 25 rises. At 50 mm they earned 20, 20, 22 and 21 powers. Separately cross 18 observed hand velocities with 18 spins in each context. Recall vs deletion changed the restored rise totals by −93, 0 and +94 over 324 combinations per arm. The expected six-drop total changed from 9.198 to 9.201. The advantage on arm 3 nearly cancels the loss on arm 1. These are dependent physical calculations using recorded movements. No actor saw the alternate images.

## Reproduction

The independent checks reissued 6,300 reads, verified 2,143 learned decisions and reconstructed 12,192 actuator receipts including pauses. Recorded compute was 469.03 CPU s for generation and verification, 23.80 for the preparation comparison and 53.03 for release sensitivity, excluding plotting and tests. Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with Matplotlib. To check the archived data from the repository root, run the first two commands. For regeneration use a separate clean copy with only CL1779 generated outputs absent. Timings affect hashes.

```sh
sha256sum -c artifacts/cl1779_wrist_recall/files.sha256
.venv/bin/python -m pytest -q tests/test_wrist_recall.py

for g in 0 1 2
do
  for mode in recall prior pool delete
  do
    .venv/bin/python -m scripts.continual.wrist_recall_play "$g" "$mode"
  done
  .venv/bin/python -m scripts.continual.wrist_recall_verify "$g"
done
.venv/bin/python -m scripts.continual.wrist_recall_score
.venv/bin/python -m scripts.continual.wrist_recall_delivery
.venv/bin/python -m scripts.continual.wrist_recall_margin
.venv/bin/python -m scripts.continual.wrist_recall_plot
.venv/bin/python -m pytest -q tests/test_wrist_recall.py
```
