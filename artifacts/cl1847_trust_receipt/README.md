# CL1847 · Can the learner remember when copying a movement went wrong?

**The first public Desk movement improved from 7.718 to 4.826 counts of prediction error. Removing simulated bounce examples erased the benefit.** Those examples already use parameters and a disturbance derived from Desk recordings. Later Desk error rose slightly against simple retrieval. Preserve the comparison as a failure of independent transfer. No commands were issued.

## Two kinds of memory

Follow [CL1842](../cl1842_travel_attention/README.md)'s observation order and timing corrections on 270 existing movements. Append 24 later simulated [CL1794](../cl1794_side_play/README.md) drops from the [CL1807](../cl1807_recoil_tree/README.md) challenge, for 7,125 decisions. No source labels enter either shared estimate. Each example is invisible until both measured transitions have completed. Reproduce the original 5,856 absolute forecasts to numerical tolerance. The initial check caught a mismatch in the empty-store comparator. It now returns zero when empty as in CL1842. A separate streaming interface reproduces the shared predictions across all 294 movements.

The first store uses recent commands, measured travel and accumulated tracking disagreement to forecast the next two samples. Use the same absolute distance as CL1842 for the seven nearest transitions plus ties. The second store predicts whether copying their average beats continuing at the current velocity. It sees the distance to the earliest retained neighbor, total support after the [fixed prior](../cl1842_travel_attention/SUPPORT.md), log scale differences, variation among responses, magnitude of their disagreement with current motion, tracking disagreement and reciprocal age.

Every completed prediction teaches the mixture, including large errors. Let d be the displacement difference between the recalled forecast and the current motion extrapolation, and e the measured residual from extrapolation. On each joint, the absolute error of a mixture fraction f is |e − f d|. This gives a vote for e/d weighted by |d|. Suppress axes without disagreement. Normalize each movement step's weights by one plus their sum. Use the weighted median of the votes on the 16 nearest earlier choices, allowing ties, plus two prior votes for the support rule. Clip the fraction to [0,1]. Both predictions precede their outcomes, including when future commands change.

## Results

Two-read mean absolute encoder error in counts, averaged across joints, then at most five early decisions, then movements. Local quality uses only earlier choices on this source but the same shared movement forecasts. Isolated restricts both stores. Changed simulated cases count as the same source as earlier simulation for these controls. Fixed freezes both stores after group two. Delete removes CL1709 simulated examples from both stores.

| Window | n | Raw absolute | Fixed support | Learned | Local quality | Isolated | Fixed | Delete |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First simulated drop | 1 | 17.106 | 4.378 | 6.612 | 4.378 | 3.342 | 6.612 | 10.566 |
| First Desk | 1 | 7.718 | 6.638 | 4.826 | 6.638 | 7.197 | 4.826 | 8.162 |
| Desk 51–58 | 8 | 1.255 | 1.575 | 1.290 | 1.313 | 1.285 | 2.159 | 1.296 |
| Later table | 115 | 1.566 | 1.601 | 1.483 | 1.465 | 1.465 | 1.607 | 1.474 |
| Later simulated | 12 | 2.130 | 2.300 | 2.159 | 2.158 | 2.168 | 2.550 | 3.901 |
| Changed simulated | 24 | 1.594 | 1.647 | 1.588 | 1.590 | 1.592 | 3.446 | 1.337 |

At the first Desk write the learned and fixed support rules made the same wrist prediction, −.65 count versus zero measured. They both corrected the earlier −56.2 absolute prediction. Improvements from learning arose later in the movement. On changed simulated drops deleting the earlier simulation hurt the first movement but helped across all 24. Retaining knowledge and knowing which knowledge applies remain distinct requirements.

This comparison grades forecasts under specific behavior on inspected records. The two-read horizon is not a constant duration on Desk. No independent hardware test. [CL1849](../cl1849_response_library/README.md) tests a prior without the Desk disturbance or any bounce movement. [Evaluation](../../scripts/continual/trust_receipt_score.py).

## Independent review and closest distance

The nearest set includes ties and is ordered chronologically. The first support feature therefore reads the distance of the oldest example within that set. [Repeat the analysis](CHECK.md) with just this measurement replaced by the minimum. The first simulated error changed 6.612 → 3.754. First Desk changed 4.826 → 4.804, later Desk 1.290 → 1.323, later table 1.483 → 1.482, changed simulations 1.588 → 1.610. First Desk after removing the earlier simulated bounces was 7.076. This still fails the transfer requirements. The first attempted comparison read the wrong reference from an extended file list and stopped before producing scores. The [repeat](../../scripts/continual/trust_receipt_check.py) names the archive directly and verifies every target and all three unaffected forecasts. [Results](check.json.gz). Keep both Markdown plans for regeneration.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/trust_receipt.py) · [Tests](../../tests/test_trust_receipt.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.trust_receipt_score
.venv/bin/python -m scripts.continual.trust_receipt_check
.venv/bin/python -m pytest -q tests/test_trust_receipt.py
```
