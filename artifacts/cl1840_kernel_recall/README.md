# CL1840 · Remember the fast movement associated with a similar preparation

**The learner predicted its own near-term movement better on every familiar history. It lost two powered lifts in each replay panel.** Keep this as evidence for separating knowledge of the body from the motor trained with it. The forecast improvement does not justify changing the controller.

![Earlier movement helps two-read forecasts on familiar preparations but costs two powered lifts on each panel](transfer.png)

## What changed

[CL1839](../cl1839_arm_kernel/README.md) asked whether earlier responses to fast strokes could explain the current slow preparation. Here the lookup key and stored value are different. Store the response estimated at Ready alongside the eight coefficients per pitch joint learned from the ensuing fast movement. Match preparations on each joint's sum of the first three response coefficients. Use a Gaussian width of .10 per axis and reserve .08 unnormalized mass for the current estimate. This allows one prior experience to change the next action. No environment or offer identifier in the rule.

Use the same 14 historical simulations, same forecast protocol, same chronological availability and same covariances. For all predictors use the ordinary issued and measured trajectory. For play each branch has its own pitch measurements and earlier lessons. The table-conditioned motor and its bounce practice predate these comparisons. No teacher, search, gradient or simulator label in retrieval.

## Forecast on ordinary movements

Mean absolute error in counts two reads ahead over the first five eligible forecasts, equal weight per active offer. Frozen here means holding the selected response through this movement only. Each completed movement still teaches subsequent ones.

| Window | n | Ready | Pooled | Latest | Other history | Selected | Frozen |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original repeats | 23 | 2.112 | 1.362 | .716 | 2.036 | .798 | .687 |
| Original restoration | 8 | 2.127 | 1.845 | 4.457 | 2.487 | .710 | .597 |
| Original familiar | 31 | 2.116 | 1.487 | 1.681 | 2.153 | .775 | .664 |
| Original first B | 8 | 2.080 | 4.294 | 4.274 | 1.862 | 2.283 | 2.424 |
| Varied repeats | 5 | 1.566 | .733 | .733 | 1.625 | .783 | .651 |
| Varied restoration | 6 | 1.761 | 1.088 | 2.128 | 1.768 | .879 | .850 |
| Varied familiar | 11 | 1.673 | .927 | 1.494 | 1.703 | .835 | .759 |
| Varied first B | 5 | 1.910 | 2.480 | 2.496 | 1.816 | 1.748 | 1.712 |

On consecutive repeats the latest movement alone did very well. The strongest case for retrieval occurred when the arm switched back to its earlier setup. First attempts without memory tied at 2.202 and 1.632. Original first switches got worse. Holding the selected estimate fixed outperformed updating it on familiar movements. There is no evidence here of successful adaptation to every switch.

## Intervention on each film

Reissue with the same optical observations, release, activation, pan, roll and expiry. Verify ordinary commands exactly, measured pitch, simulated contacts and movement histories. Count consecutive powered lifts starting at physical contact two. Use the [existing thresholds](../cl1839_arm_kernel/README.md) and sum each offer's minimum at 13 offsets spanning ±10 ms at fixed commands. Turns count rapid reversals of the three pitch joints. Each cell pairs original and varied.

| Initial response | 45 mm lifts | 50 mm lifts | Floors 45 mm | Floors 50 mm | Measured turns |
|---|---:|---:|---:|---:|---:|
| Ready | 77 / 34 | 74 / 33 | 71 / 32 | 68 / 32 | 42 / 2 |
| Selected | 75 / 32 | 72 / 31 | 70 / 30 | 68 / 30 | 41 / 3 |
| Pooled | 75 / 31 | 72 / 30 | 69 / 29 | 66 / 29 | 39 / 3 |
| Latest | 75 / 32 | 72 / 31 | 69 / 29 | 66 / 29 | 39 / 3 |
| Slot exchange | 73 / 36 | 70 / 35 | 69 / 33 | 65 / 32 | 39 / 5 |

The selected response changed zero movements before the first ordinary contact and 33 / 12 before the second. No displaced openings. The third powered lifts disappeared on 181345 and 181348. Offer 182022 fell from three to one. No gains.

**Exchange qualification.** Other history recomputes similarity on a neighbor. Slot exchange gives that neighbor the receiving history's weights. On four offers a missing earlier movement leaves some mass on Ready, up to .373 on 182012. [CL1843](../cl1843_response_split/README.md) filled all required slots from earlier evidence and separated the effects of preparation and active motion. It confirmed the forecast improvement and all four losses.

The changed actions never received new camera measurements. No responsive trial, live test, qualification or promotion. [CL1841](../cl1841_kernel_drive/README.md) tests a separate action readout using the same evidence.

[Plot source](../../scripts/continual/kernel_recall_plot.py) · [Reissue](../../scripts/continual/kernel_recall_film.py)

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/kernel_recall.py) · [Tests](../../tests/test_kernel_recall.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
for start in 0 12 24 36; do
  .venv/bin/python -m scripts.continual.kernel_recall_film original "$start" "$((start+12))"
done
for start in 0 12; do
  .venv/bin/python -m scripts.continual.kernel_recall_film varied "$start" "$((start+12))"
done
.venv/bin/python -m scripts.continual.kernel_recall_film
.venv/bin/python -m scripts.continual.kernel_recall_plot
.venv/bin/python -m pytest -q tests/test_kernel_recall.py
```
