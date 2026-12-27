# CL1919 · What the real camera logs can tell us about rebound

**Save both ball and blade centers when possible.** The [real Desk 65 export](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/README.md#L91-L95) has enough observations to compute relative motion. Its gaps do not identify how much the blade moved. On the same simulated histories, plausible assumptions about camera age changed which movement the learner would pick next. No measured real restitution or play result follows.

## Practical tool for existing local records

[Read-only review command](../../scripts/continual/gap_evidence_review.py) · [Synthetic numeric example](example.json) · [Format audit](format.json) · [Additional plan](READY.md). From the environment described below run the following, substituting one or more saved non-demo Ready v3 numeric JSON files from the same setup in chronological order. Start a separate invocation for a different setup. No arm or camera connection, uploads, motor suggestions, file writes or approval to move.

```sh
.venv/bin/python -m scripts.continual.gap_evidence_review artifacts/cl1919_gap_evidence/example.json
```

The tool checks the existing format, a stationary optical anchor, matching encoder and delivery times, and the absence of substituted or incomplete exchanges in the review window. `first_proxy` estimates the first visible rebound relative to the blade. `contrasts` counts usable slower arcs. `running_proxy` uses current and earlier measurements to estimate the apparent ratio at 1 m/s. `relative_proxy_by_age_ms` repeats the estimate using only relative separation and a local encoder projection at three assumed ages. A closer match is not a measurement of exposure time. A missing value means the corresponding estimate was unavailable. One release alone cannot distinguish material, timing and movement effects.

## What was measurable

Use pinned public numeric records only. The eight Desk 65 streams (51–58) had 215 visible gap samples among 225, median interval 32.01 ms and 19 intervals above 45 ms. Each supplied at least one contrast under each tested substitution. The first apparent ratio at assumed 40 ms ranged from .47 to .69, and two of the eight individual within-release slopes were negative. At a different assumed age the apparent ratio could shift by several hundredths on the very same movement. The strikes, grip, masks and optical clock differ from simulation. No known physical coefficients, actual contact times or absolute face tracks are supplied here.

In simulation, remove individual centers but keep the normalized difference and host clocks, and use the local pitch-angle projection from the three encoders. The 96 [CL1916](../cl1916_recognize_motion/README.md) histories had 2,847 visible marks of 3,207 and median interval 32.00 ms. Replay the cross-release choice, using only outcomes from the selected movement. Changes count disagreements with the full-center choice on 24 releases in each sequence. C means constant and S speed-dependent. Switched histories share the same releases.

| Face estimate | Usable contrasts, /96 | Choices changed C / S / CCSSCC / SSCCSS | Powered totals in that order | Measured rapid turns in that order |
|---|---:|---:|---:|---:|
| Original centers | 92 | 0 / 0 / 0 / 0 | 35 / 47 / 34 / 42 | 24 / 36 / 24 / 30 |
| Stationary | 92 | 11 / 2 / 9 / 5 | 33 / 48 / 37 / 43 | 31 / 38 / 31 / 37 |
| Encoder, 10 ms | 79 | 8 / 2 / 11 / 5 | 34 / 48 / 36 / 43 | 29 / 38 / 29 / 37 |
| Encoder, 40 ms | 91 | 6 / 3 / 7 / 8 | 35 / 48 / 36 / 44 | 28 / 37 / 28 / 36 |
| Encoder, 70 ms | 92 | 1 / 1 / 5 / 3 | 35 / 47 / 35 / 43 | 24 / 35 / 22 / 29 |

The stationary approximation selected mixed 15 times on steady C and 20 on steady S, vs 4 and 18 with full observations. Some biased substitutes scored more by using the more abrupt response. They do not establish which age is correct. These comparisons change only the evidence available for the **next** drop. Each underlying movement had its original complete views. The 96 recordings include 48 paired movement choices.

The [Ready format check](../../scripts/continual/gap_evidence_export.py) exported simulated observations, supplying a synthetic resting blade survey from five initial detections. All passed the anchor, 92 had an initial usable estimate and the same four lacked one. The first ratios agreed within 2 × 10⁻¹⁵. In 27 cases later evidence changed under the parser's limited review window, including 15 changed counts. On each six-drop sequence holding movement and law fixed, the resulting running estimate moved by up to .057. These checks establish numeric compatibility on generated exports. They cannot reconstruct missing absolute data in the historical CSV.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/gap_evidence.py) · [Tests](../../tests/test_gap_evidence.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.gap_evidence
.venv/bin/python -m scripts.continual.gap_evidence_export
.venv/bin/python -m pytest -q tests/test_gap_evidence.py
```
