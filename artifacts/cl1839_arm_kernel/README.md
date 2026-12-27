# CL1839 · What the arm can remember from its previous movement

**The response estimate can change a stroke in time. Picking a past stroke by its fit to slow preparation failed.** On existing Desk 65 records, carrying an average from earlier activations looked more promising. There is no command change on hardware here.

## Does the controller use it?

[Action check](action.json.gz) on [48 simulated drops](../cl1813_repeat_land/README.md) in eight A,A,A,B,B,A histories and [24 more](../cl1820_context_reuse/README.md) in six A,A,B,A histories with varied preparations. The second set includes material changes, arm changes and both. These are earlier development cases. The player has practiced both table and bounce. Keep the optical history, side movements, limits and expiry fixed, including activation. Check the initial tape exactly, measured pitch and simulated contacts to numerical precision. In the ordinary table-conditioned estimate after Ready, replace the sum of the first three response coefficients on each pitch joint with either .18 or .82. Preserve the first coefficient and split the change equally over the next two. These are sensitivity probes.

| Panel | Active | Differ before contact one | Differ before two | Different lift count | Ordinary lifts | .18 | .82 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 47 | 3 | 46 | 14 | 77 | 67 | 78 |
| Varied | 22 | 1 | 22 | 5 | 34 | 33 | 32 |

Times are relative to ordinary contacts. Lifts count consecutive powered rises from contact two with at least 45 mm rise and upward blade speed above 50 mm/s before expiry. Most leverage is **after the first contact**. Ratings assume the retained images would still be observed.

## Can we tell which earlier stroke to use?

Estimate eight coefficients per joint after a movement, regressing the next measured increment on the last eight issued changes in encoder counts. Use ridge 9 toward the initial Ready fit. To retrieve, measure how well each earlier response explains the current slow preparation. Combine joint errors with .65 count scale and a novel-body alternative at .68 count RMS. Blend the response coefficients while keeping current covariance. No labels or subsequent targets in selection. The ordinary within-movement recursive fit continues from that point.

Predict net displacement two reads ahead after each write, assuming no subsequent change in command. Grade against what actually happened including any subsequent write. Average absolute error equally over axes, first five eligible decisions per drop, then drops. Full per-step and one- to three-read results in the archive. No usable movement on 181311, 182014 or 182023. Familiar means repeat or restored. First B can include unchanged arm response. Starting a fresh history ties by construction.

| Window | n | Current Ready | Pooled | Last | Selected | Selected without within-stroke update |
|---|---:|---:|---:|---:|---:|---:|
| Original familiar | 31 | 2.116 | 1.487 | 1.681 | 1.830 | 1.720 |
| Original first B | 8 | 2.080 | 4.294 | 4.274 | 3.373 | 3.421 |
| Varied familiar | 11 | 1.673 | .927 | 1.494 | 1.633 | 1.526 |
| Varied first B | 5 | 1.910 | 2.480 | 2.496 | 2.160 | 2.154 |

The matched fit lost to average memory in both familiar panels. A model learned on large, fast changes can fit a small preparation poorly. [CL1840](../cl1840_kernel_recall/README.md) instead compares preparations directly. For this family the neighboring history control transfers weights by slot. An absent lesson leaves its mass on the current estimate. Use [CL1843](../cl1843_response_split/README.md) for a complete exchange on the CL1840 variant.

## Public Desk 65 records

[Public numeric extracts](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) have no equivalent preparation. Start with the same historical response prior for each offer, then learn within it. Carry earlier movements chronologically in the two memory controls. Angles use the exported precision, with a zero initial command offset. Two reads need not span equal time.

| Attempt | Restart prior | Mean of earlier fits | Latest fit |
|---|---:|---:|---:|
| 41 | 4.860 | 4.860 | 4.860 |
| 42–50 | 3.620 | 1.794 | 2.717 |
| 51–58 | 3.333 | 1.953 | 2.289 |

There is useful predictive information in the earlier real movements. These are familiar development records with a change of player between 50 and 51. The first activation sees no new knowledge, and this forecast does not say how the arm would respond to a different command. No new play, hardware operation or change to Ready.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/arm_kernel.py) · [Tests](../../tests/test_arm_kernel.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.arm_kernel_action
.venv/bin/python -m scripts.continual.arm_kernel_score
.venv/bin/python -m pytest -q tests/test_arm_kernel.py
```
