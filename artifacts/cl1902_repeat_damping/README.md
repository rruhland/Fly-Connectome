# CL1902 · Can one earlier bounce predict a different material?

**Use the last drop as a strong baseline.** Its camera error cut later rise error from 27.58 to 6.66 mm with stable material. With two unannounced switches it gave 9.15 mm. Applying that information to the earlier reversal increased consecutive powers from 60 to 69 on paired reissues. Freezing the first lesson also gave 69. Measured rapid turns increased sharply. Stop before fitting a more elaborate controller in this family.

[Memory](../../scripts/continual/repeat_damping_memory.py) · [Mechanical checks](../../scripts/continual/repeat_damping_score.py) · [Measurement](../../scripts/continual/repeat_damping_report.py) · [Scores](summary.json) · [Which part transfers?](../cl1903_material_partition/README.md)

## One physical difference

Four new simulation setups, six releases per setup with varying height, lateral drift and spin, plus two held controls. Run the same setup, sensor, release and arm twice. Use delayed and oscillating responses with the same inferred table prior, Ready, permitted starts, eligibility and stopping as [CL1884](../cl1884_short_flight/README.md). Use the original camera placement. Keep within-drop arm learning. All 48 drops activated. All four held controls stayed idle. The two branches on each release matched exactly on Ready and observations and actions before first contact.

Compare a fixed .62 coefficient with the speed-dependent damping of [CL1549](../cl1549_impact_law/README.md) matched to .62 at 2 m/s. No radius term or added blade kick. Median absolute difference in effective coefficient across 24 pairs was .007 on the first collision, .062 at the second and .144 at the third. This is a deliberately constructed ambiguity in simulation. Later real impacts remain uncertain. The native Python camera simulations saw their own physical outcomes. Independent compiled reissue checked all first five collision fields and original joint requests and measured pitch responses.

## What reaches the motor

Use the first eligible [CL1899](../cl1899_reversal_margin/README.md) camera revision after five active intervals. This requires the original ratio and phase window. Estimate the next rise by reflecting the reported incoming speed with a .17 m/s blade estimate. After a completed drop, subtract this prediction from the [CL1862](../cl1862_arc_balance/README.md) camera estimate of the rise after the second visible low. Clip the residual at ±40 mm. Skip missing observations. Correct the next estimate by the sum of prior residuals divided by the number of lessons plus one. The resulting height scales the [CL1895](../cl1895_shared_reversal/README.md) reversal from zero at 50 mm to full at 68 mm. No physical contact, material tag, offer index or evaluator outcome enters the predictor. Each history starts empty.

For the changed movements, reissue through the motor, encoders, observer and simulated contacts at the original and 12 shifted times within ±10 ms. Keep original camera readings, expiry and later optical lessons. They record the results of the reference movement only. These comparisons cannot show that learning from a changed movement's own cameras would preserve the benefit.

## How useful was the lesson?

The two steady laws provide 44 timely forecasts with a median 71 ms lead, including 36 follow-ups. The other four releases stay in play counts. Score against physical rise after the second contact before expiry. Compare an earlier residual mean with the latest residual, freezing the first observed residual, reversing the mean, or importing the mean from the opposite history on the same setup. The latter uses a paired control inaccessible during actual play. For switch tests interleave the original films A A B B A A, also starting with B. No switch signal. Both orders together use exactly the same drops as the steady tests.

| Later offers | Count | Reset | Mean | Latest | First | Reverse | Opposite history |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed coefficient | 18 | 22.16 | 8.95 | 6.23 | 6.76 | 35.88 | 6.87 |
| Damping | 18 | 32.99 | 13.53 | 7.10 | 8.22 | 52.46 | 20.11 |
| Both steady | 36 | 27.58 | 11.24 | 6.66 | 7.49 | 44.17 | 13.49 |
| Both switching | 36 | 27.58 | 12.22 | 9.15 | 9.14 | 43.75 | 12.13 |
| First after change | 8 | 27.21 | 14.68 | 11.83 | 11.70 | 40.44 | 12.82 |
| First after restoration | 6 | 32.99 | 11.31 | 12.86 | 8.69 | 54.67 | 11.31 |

Mean absolute errors in mm. On eight first offers all estimates had 20.54 mm error. The mean beat reset by at least 14.18 mm when omitting any one setup in steady play. It lost to latest. On the 36 later steady offers, copying the previous observed height outright gave 6.38 mm in the [follow-up](../cl1903_material_partition/README.md). The measured advantage over reset does not isolate a sophisticated model of the material.

## Did that improve movement?

| Rule on 48 steady offers | Powers 45 / 50 mm | Timing floors | Open / pair | Measured / issued rapid turns | Measured speed °/s | Jerk per speed |
|---|---:|---:|---:|---:|---:|---:|
| No reversal | 60 / 58 | 58 / 55 | 48 / 12 | 40 / 44 | 17.81 | 466 |
| Full when eligible | 72 / 62 | 67 / 58 | 47 / 25 | 92 / 157 | 18.25 | 505 |
| Reset | 60 / 59 | 59 / 57 | 48 / 12 | 40 / 49 | 17.86 | 465 |
| Mean | 67 / 62 | 64 / 59 | 48 / 19 | 61 / 104 | 18.13 | 489 |
| Latest | 69 / 63 | 66 / 58 | 48 / 21 | 72 / 112 | 18.18 | 492 |
| First | 69 / 60 | 65 / 57 | 48 / 21 | 60 / 105 | 18.16 | 491 |
| Reverse | 60 / 59 | 59 / 55 | 48 / 12 | 41 / 52 | 17.77 | 467 |
| Opposite | 67 / 63 | 64 / 59 | 48 / 19 | 70 / 107 | 18.08 | 489 |

A power requires a rise of at least 45 mm and upward blade speed over 50 mm/s, continuously after the first collision until a miss or expiry. No triples. All latest and mean openings preserved. First offers unchanged vs reset. With latest, fixed 24 → 29 and damping 36 → 40. All five extra fixed-law pairs were in one setup. Four of nine extra powers remain after dropping the best paired setup. Of 41 changed tapes, 23 made a half-count change by the second contact. Mean 500 ms travel .213° unchanged to .214° with latest. Both switch orders together gave 69 with latest and 69 with first again. Latest had 66 / 56 timing floors. No gain unique to continual updating and no promotion. Generation 267.19 CPU seconds and verification 122.29 s plus .42 s for summaries.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/repeat_damping.py) · [Tests](../../tests/test_repeat_damping.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.repeat_damping constant
.venv/bin/python -m scripts.continual.repeat_damping speed
.venv/bin/python -m scripts.continual.repeat_damping_score
.venv/bin/python -m scripts.continual.repeat_damping_report
.venv/bin/python -m pytest -q tests/test_repeat_damping.py
```
