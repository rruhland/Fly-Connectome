# CL1697 · A simulated shoulder can reverse before reaching its target

**A switching model reproduced the early turns on 51 and 52. Its apparent precision depended heavily on encoder rounding.** Keep this as a diagnostic stress alongside the established unchanged and signed disturbances. It missed all four other abrupt turns and started the opening movement in the wrong direction. No change to the controller, simulator defaults, hardware, stop decisions or qualification.

[Initial protocol](PROTOCOL.md) · [Response](../../scripts/continual/capture_band.py) · [Score](../../scripts/continual/capture_band_score.py) · [Data](results.json.gz) · [Public Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

## Why average motion could miss this

The two early shoulder reversals occurred when the reported shoulder was respectively zero and three counts from the requested offset. Those offsets have different origins. Absolute tracking error is unknown. The [smooth spring model](../cl1661_relaxing_shoulder/README.md) and [coupled command response](../cl1690_coupled_response/README.md) missed both. Here a moving shoulder can enter a region around its delayed target and return some of its incoming speed immediately. The threshold can give sharp changes even under unchanged commands.

Use nominal 30 Hz, one count = 360/4096°, initial rest and fractional delay on the actual command stream. From rest start when the absolute delayed gap exceeds width plus hysteresis. In motion add the gap times drive to retained velocity. Capture if the last interval crossed the current delayed target, or if still approaching within width plus lookahead times speed. Then reverse a fraction of speed and let it decay until release. Position always advances by the new velocity. No later measurements reset the trajectory. This is a hypothesis about motion. The pitch traces cannot identify a mechanical brake, load, firmware behavior or motion of the taped blade.

## Initial experiment

Train on 41–50 with CL1661 loss in squared counts. Each of four searches started with 32,768 uniform samples and added 49,152 local samples. Screen constant holds for cycling. Retain fits within 25% of each minimum. A turn requires consecutive opposite steps of at least two counts at the correct read and sign. A strong match also needs two-read displacements within two counts on approach and one on return. The last two columns are hindsight counts over correlated samples. They have no frequency interpretation.

| Variant | Best loss | Close samples | Both early turns | Both strong |
|---|---:|---:|---:|---:|
| Linear | 23.65 | 48,926 | 0 | 0 |
| Stop without recoil | 19.34 | 27,120 | 0 | 0 |
| Fixed width with recoil | 18.01 | 18,826 | 1,104 | 35 |
| Speed-dependent width with recoil | 17.67 | 18,886 | 1,022 | 12 |

Every R7 winner missed all six R8 turns. Choosing by the first ten unrounded simulated increments against measurements on 51 also missed all later turns. Restricting that choice to the four increments around the measured extremum on 51 gave +1,+1 after the low on both 51 and 52 with speed-dependent width. Fixed width achieved a strong 52 match but generated eight extra turns on 52–58 including three on repeated pitch targets. **The planned selection failed.** Neither recoil variant had a close sample covering any of the other four events.

## What one observed event could specify

[Supplemental protocol](TRANSFER.md) · [Selection](../../scripts/continual/capture_band_transfer.py) · [Results](transfer.json.gz)

After seeing the above results, require a strong match on 51 first, then take the lowest R7 loss. This post hoc comparison uses previously inspected histories throughout. Of 24 surviving speed-dependent fits, 12 matched 52 strongly and 11 of those kept extras within the stated limits. Of 41 fixed-width fits the figures were 35 and 29. Neither group cycled by the specified end-of-extension criterion on any of the 18 histories.

| Measured turn | Pitch repeated | Write | Measured steps | Selected speed-dependent steps |
|---|---|---|---|---|
| 51 / 8, used for selection | yes | yes | −7, −4, +2, +1 | −4, −5, +2, 0 |
| 52 / 8 | yes | no | −5, −5, +2, +1 | −4, −5, +2, +1 |
| 53 / 23 | no | yes | +1, −2, +6, +2 | +1, +2, +2, +3 |
| 56 / 7 | no | yes | −1, −2, +3, +2 | 0, +1, 0, −1 |
| 56 / 23 | yes | no | −2, −2, +2, +1 | −1, 0, 0, 0 |
| 57 / 16 | no | yes | −1, −3, +2, +6 | +1, 0, +1, +1 |

The speed-dependent selection had no extra turns on 52–58, including similar openings on 53 and 55. Setting only restitution to zero removed both early returns. The fixed-width selection missed 52 and generated two extras. The higher support count with fixed width argues against attributing success to the speed term.

Of 26 unchanged-pitch intervals with zero measured shoulder change on 52–58, one acquired a simulated step of at least two counts. From the final write selection through the recorded end, total measured travel was 30 counts vs 23 simulated on 52–58. On 56 it was 13 vs five. In the extra half second **beyond** recorded endpoints the same response added 2.76 counts on 56 and 10.88 on 58. These extensions lack measured counterparts. At read four the model was already at −3.32 and −3.04 on 51 and 52 against +2 and +1 observed. The nominal match masks serious errors in timing and direction.

## Why the matching turns are fragile

[Offset protocol](PHASE.md) · [Exact calculation](../../scripts/continual/capture_band_phase.py) · [Results](phase.json.gz)

On 52 the unrounded return steps were only +1.245 and +.983 counts. Either ±5 ms delay or ±.49 count rounding shift gave +1,+1. Eleven of 16 single-count perturbations to the first eight requested offsets lost the abrupt return. A change to the threshold label can mask a similar continuous path.

Partition all rounding offsets spanning one count wherever any relevant position would cross a rounding boundary. The selected fit strongly matches 51 over 14.05% of the interval, 52 over 24.50%, and both over only **8.06%** using one common offset. With two independently varied offsets the corresponding area is 3.44%. No 51-conditioned fit in either family covered both at every offset. None matched either strongly after erasing recoil. These widths show sensitivity and do not estimate hardware probabilities.

For a subsequent simulated challenge use the selected parameter vector in `transfer.json.gz → models.capture.selected.p` with `capture_band.simulate` on shoulder counts, zero restitution at identical parameters and an unchanged comparator. Compare continuous movement through actual exposure and collision times as well as signed integer steps. The early counter-motion and late 56 remain unsolved. No new actions, active play, online benefit or readiness were tested here.

## Reproduce

Verify the hashes first. Regenerate in a separate copy with the three output archives absent and the public Git object available. Timings embedded in the outputs vary. Python CPU excluding imports was 7.80 s for the primary comparison, 5.05 s for the supplement and .12 s for the offset calculation. Ten tests passed in .89 CPU seconds including imports.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --check artifacts/cl1697_capture_band/files.sha256
.venv/bin/python -m scripts.continual.capture_band_score
.venv/bin/python -m scripts.continual.capture_band_transfer
.venv/bin/python -m scripts.continual.capture_band_phase
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_capture_band.py
```
