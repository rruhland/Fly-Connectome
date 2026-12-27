# CL1841 · Can a trained joint correction use a better prediction?

**A single rescue in 24 varied preparations and four lost lifts on 48 earlier offers.** Neither the new correction nor the equally trained control met the requirements for a responsive camera trial. Leave the player unchanged.

## Preserve the ordinary feedback loop

[CL1840](../cl1840_kernel_recall/README.md) used earlier movements to change the starting response of the ordinary actor. Here keep the ordinary actor's belief and updates intact. Read off differences in predicted response after three and five samples between current Ready and the earlier movement estimate. Divide by .28 and clip at ±2. For each pitch joint use its own difference and the average across joints. Multiply these four inputs by five smooth basis functions of estimated time to arrival centered at 9, 5, 1, −3 and −7 reads with width 2.2. Add at most eight rate units per joint before the ordinary limits. There is no search during the movement.

[Training](../../scripts/continual/kernel_drive_fit.py) used 76 eligible paired examples from CL1765, CL1774 and CL1771. Earlier hits in practice can come from the identical release or opposite spin. These are synthetic pairings, and the test panels contributed no practice movements. Score multiple contacts and motion costs under three timing shifts using 16 mirrored perturbation pairs per generation for 24 generations. Train the constant comparison independently with the same budget and recall mass as its only input. The learned terms can change over the stroke for both. Practice score for powered lifts went from 123 to 126 for both. [Weights and trace](fit.json).

## Fixed observation comparison

Use the CL1840 held-camera reissue, 72 offers including three without a usable movement. Keep separate histories for each acting variant. The swapped response comes from the next ordinary history, retaining the slot availability caveat in CL1840. Reversed sign retains learned weights. Counts pair original and varied panels. Floors sum per-offer minima under 13 fixed-command timing offsets spanning ±10 ms.

| Rate correction | Powers 45 mm | Powers 50 mm | Floors 45 mm | Floors 50 mm | Measured turns |
|---|---:|---:|---:|---:|---:|
| None | 77 / 34 | 74 / 33 | 71 / 32 | 68 / 32 | 42 / 2 |
| Selected | 73 / 36 | 71 / 35 | 71 / 34 | 67 / 34 | 45 / 2 |
| Constant | 77 / 34 | 75 / 33 | 70 / 33 | 67 / 32 | 43 / 2 |
| Swapped | 74 / 32 | 71 / 31 | 68 / 31 | 65 / 30 | 46 / 7 |
| Pooled | 72 / 35 | 70 / 34 | 70 / 33 | 66 / 33 | 40 / 2 |
| Reversed | 77 / 33 | 74 / 32 | 71 / 32 | 66 / 31 | 52 / 6 |

The selected correction changed movement before ordinary contact two in 31 / 14 cases and never before contact one. No earlier opening was displaced. Four original losses on 181320, 181324, 181345 and 181348. Both extra lifts came on the single restoration 182008, from zero to two. The benefit vanishes on omitting that history. [CL1843](../cl1843_response_split/README.md) also rescued this offer with an unrelated initial estimate. Its sensitivity to a different movement makes it poor evidence of useful association.

The movement still inherits earlier bounce practice. The gains did not generalize even on these known simulations. Further fitting the same readout on these cases would not settle the value of body learning. Test the effect of changing movement on the actual next rebound before expanding training.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/kernel_drive.py) · [Tests](../../tests/test_kernel_drive.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.kernel_drive_fit
.venv/bin/python -m scripts.continual.kernel_drive_score
.venv/bin/python -m pytest -q tests/test_kernel_drive.py
```
