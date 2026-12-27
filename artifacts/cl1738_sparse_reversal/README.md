# CL1738 · Which sparse drops show large sideways travel?

[Local review kit](sparse-review.zip) · [Instructions](START.md) · [First protocol](PROTOCOL.md) · [Fallback](FALLBACK.md) · [Camera check](MOTION.md) · [Tests](../../tests/test_sparse_reversal.py)

**Use a fixed table camera and review existing drops only.** The kit flags leftward or rightward travel on the first apparent rebound. It found 49 of 65 large drifts on development recordings with alternate images removed and 26 of 34 in two additional archives. On the latter the older equal-height comparison found 19. All are simulations. A moving camera produced wrong directions even after screening. Neither the flag nor its absence determines a motor adjustment.

## Scope and evidence

The [Ready v3 audit](../cl1733_ready_optical_check/README.md) establishes the saved fields at [the public logger revision](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/bouncing). A separate table ball track, survey and numeric frame and read times are essential. The public [Desk 65 extract](../cl1729_gravity_precision/README.md) has relative displacement and too little held history for this validation. The kit reads local JSON without connecting to Ready or writing to the folder. It assumes that an unmirrored table view preserves the tested lateral projection. No private data, device, control or settings access.

Use CL1733's numeric export on archived detector marks. [CL1421](../cl1421_sparse_camera/README.md) actually captured simulated table images at 48 ms. Preserve activation when deleting every other image from CL1693 erase and CL1705, CL1709 and CL1726 prior, leaving primarily 64 and 80 ms gaps. Apply the deletion to two additional public archives, CL1680 and CL1684 fixed, after the first study. These cases have distinct seeds but previously studied environments. A missing activation counts as no measurement, three in CL1421 and one each in CL1680 and CL1684. All 28 recorded holds, plus four matched adaptation holds, were inactive and rejected. This does not test false activation.

Grade the sign and magnitude against simulated y velocity just after the first contact. Large means absolute velocity ≥40 mm/s, equivalent to 8 mm over .2 s. Goal on each panel was ≥60% of large events, ≥90% precision among flags and no opposite direction. Correct requires the same sign and a large true speed. Report absolute error among supported estimates in mm/s. The tests use no physical state in the readers.

| Images | Releases | Large | Chord correct | Reversal correct | Combined correct | Kit correct / flagged | Supported | Mean error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 48 ms | 32 | 32 | 25 | 27 | 27 | 26 / 26 | 27 | 11.03 |
| Alternate | 96 | 65 | 35 | 35 | 52 | 49 / 49 | 77 | 4.07 |
| Additional alternate | 48 | 34 | 19 | 20 | 26 | 26 / 26 | 39 | 4.20 |
| 48 ms perturbed | 128 | 128 | 95 | 106 | 106 | 104 / 104 | 108 | 11.49 |
| Alternate perturbed | 384 | 260 | 135 | 138 | 203 | 196 / 199 | 305 | 6.78 |
| Additional perturbed | 192 | 136 | 75 | 80 | 103 | 101 / 101 | 155 | 6.07 |

Each perturbed row reuses every release four times, two seeded draws per ±8° image rotation, independent .75 mm nominal centroid error per axis, up to ±3 ms stamp error clipped to read time and .35° standard deviation for outline angle. These sensitivity checks cannot measure real camera noise independently. All three additional flags in the alternate stress row were small true speeds. No opposite flag in this table. Seven of the 305 numeric estimates in that row had the wrong sign and remained unflagged. The kit is selective even on clean data. The four CL1684 groups recovered 4/5, 1/4, 6/6 and 3/4. CL1726's last group recovered 0/1.

## What supplied the extra evidence?

1. [Fit the reversal](../../scripts/continual/sparse_reversal.py) after three held table sightings. On at least six marks, fit a continuous velocity change at candidate times every 2 ms within 54 ms of the first visible low. Average a positive-part time function over a 16 ms exposure. For each candidate remove an intercept, linear time and that averaged function separately from both coordinates. Fit acceleration to the vertical residual with a weak prior near gravity. Choose time by vertical fit. Estimate gravity mixing from horizontal versus vertical residuals. Project both outgoing linear slopes perpendicular to that direction. This uses the full apparent rebound retrospectively. A visible reversal cannot verify contact.
2. Check the sign over nearby fits and a .5 mm horizontal RMS perturbation after detrending. Ignoring mixing on the same supported alternate stress records gave 22.74 mm/s mean error and two opposite flags, versus 6.04 and zero. Requiring the whole sensitivity range above 40 instead of only the point estimate reduced correct clean alternate calls from 35 to 32. The sensitivity range omits scale, timing and projection systematics.
3. The original fit alone missed the coverage goal on alternate frames. Only 29/96 had both a reversal and a [chord](../../scripts/continual/ready_optical_check.py). On those marks the mean absolute errors were 3.37 and 3.74 mm/s. On 25 shared 48 ms releases the chord was better, 9.57 versus 10.41. In the [exploratory combination](../../scripts/continual/sparse_drop_review.py), take the reversal first and the wrist-confirmed chord only when that fit is absent. Suppress opposed large signs. This added 22 estimates on alternate images. The additional archives were scored after defining this fallback. Both the combination and the later motion screen are exploratory.
4. [Screen the nominal direction](../../scripts/continual/sparse_motion_check.py) by translating the face and ball in the same image at ±40 mm/s for .6 s starting at activation or 100 ms later. Withhold a flag unless all four recomputed point estimates preserve the sign. The original estimate stays visible. An audit found that pre-window clutter could affect the shift scale. The released kit uses the same accepted held reference as its original measurement. Both full and sparse examples now preserve the result under unrelated earlier marks.

Estimating static tilt was less reliable. Compare the apparent held blade angle minus fitted gravity to mounting angle plus three settled pitch readings at −.2 s. The exporter transforms one measured stationary outline into registered coordinates and repeats it as a calculation control. Nominal 1° tilt recovered 16/21 at 48 ms and 12/48 on alternate frames. Perturbations yielded one and two opposite flags respectively. Reflection of the unperturbed view negated both fitted components, verified wherever supported. The kit omits orientation.

## When a direction misleads

Impose both signs of coherent lateral camera motion on all 48 additional releases, leaving the ball physics unchanged. Scale by the first three available ball radii for the external challenge. Each line has 68 large instances among 96 views. Opposite flags overlap the small false positives.

| Shift start | Speed mm/s | Correct before / after screen | Final calls | Small false positives | Opposite |
|---|---:|---:|---:|---:|---:|
| Activation | 40 | 43 / 41 | 52 | 11 | 0 |
| +180 ms | 40 | 46 / 46 | 52 | 6 | 0 |
| +180 ms | 60 | 43 / 41 | 54 | 13 | 3 |

All fail the precision goal. The three wrong signs in the last row were 167802, 167813 and 168410. These speeds illustrate a failure mode without asserting a real vibration distribution. A moving paddle supplies no independent fixed image reference.

Finally compare the matched CL1726 prior and adapt records on 20 later drops. Omit the identical opening in each setup. Pick the smaller absolute estimated first drift when both estimates exist, keep prior otherwise. This uses both completed recordings and tests an association only. The reversal alone agreed with lower physical drift on 7/9 comparable drops. The combined estimates agreed on 14/16. Count consecutive powered hits from physical contact two, speed >50 mm/s, rise ≥45 mm before expiry per the [original audit](../cl1726_adaptive_level/README.md).

| Retrospective choice | Total | ≥1 | ≥2 | ≥3 |
|---|---:|---:|---:|---:|
| Prior | 30 | 19 | 9 | 2 |
| Adapt | 30 | 18 | 12 | 0 |
| Reversal alone | 31 | 19 | 10 | 2 |
| Combined estimates | 31 | 19 | 11 | 1 |
| Lower true drift | 32 | 19 | 12 | 1 |

Even lower true drift gave up a triple on 172614. A real camera reference and a separate prospective powered benefit without sacrificing longer sequences would be needed before acting on this cue.

## Replay

[Fit scores](scores.json.gz) · [Fallback scores](fallback.json.gz) · [Motion scores](motion.json.gz) · [Kit builder](../../scripts/continual/sparse_review_bundle.py)

Run from the repository root. Each score verifies decompressed numeric records and dependency hashes. The kit builder checks the source, archive and sample invocation. Use `--record` only for first creation with the corresponding output absent. Single-thread CPU was 31.59 seconds for retained outputs, verification and nine passing tests, approximately 63.65 including preliminary checks, inactive-record handling and the pre-repair build and test runs.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.sparse_reversal_score
.venv/bin/python -m scripts.continual.sparse_fallback_score
.venv/bin/python -m scripts.continual.sparse_motion_score
.venv/bin/python -m scripts.continual.sparse_review_bundle
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_sparse_reversal.py
sha256sum -c artifacts/cl1738_sparse_reversal/files.sha256
```
