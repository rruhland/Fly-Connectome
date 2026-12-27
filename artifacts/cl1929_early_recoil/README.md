# CL1929 · Recovering after a stronger first lift

**On the CL1916 recordings, the optical revision got 19 pairs back.** All 27 original rehearsal pairs were lost by using [CL1926 broad](../cl1926_impact_coverage/README.md) throughout. Of the 19, only 13 were original pairs. The movement still had no triples and cost more jerk. On CL1909 it retained the five softer openings, with only one pair among 12 ordinary releases. Retain this as evidence for earlier recovery training.

[Comparison](../../scripts/continual/early_recoil_score.py) uses the first available optical estimate of the initial contact. Fit only to frames delivered through that read. If the estimate equals or exceeds .58, use the new direct rates from [CL1924 independent](../cl1924_joint_surplus/README.md), preserving the same moving body model and phase. Otherwise retain the broad preparation. Test reverting to rehearsal or interpolating coefficients from .54 to .62 instead. Compare unconditional and reversed assignments. Reissue every pitch action and its encoder feedback, holding camera evidence, nonpitch actions and stop time fixed. All results are mechanical diagnostics with prior bounce practice. A changed movement could have generated different cues.

| Movement | Soft / ordinary CL1909 | Constant / speed-dependent CL1916 | CL1916 pairs / triples | 45 / 50 mm timing floors | Measured / issued rapid turns |
|---|---:|---:|---:|---:|---:|
| Rehearsal | 1 / 15 | 35 / 40 | 27 / 0 | 72 / 64 | 32 / 36 |
| Broad | 5 / 12 | 24 / 24 | 0 / 0 | 48 / 48 | 36 / 36 |
| Optical replacement | 5 / 13 | 29 / 38 | 19 / 0 | 60 / 59 | 41 / 50 |
| Unconditional when readable | 4 / 13 | 29 / 38 | 19 / 0 | 60 / 59 | 42 / 50 |
| Original preparation then unconditional | 1 / 13 | 33 / 46 | 24 / 7 | 73 / 65 | 81 / 106 |
| Optical replacement frozen after Ready | 5 / 13 | 28 / 36 | 16 / 0 | 60 / 59 | 35 / 38 |

First evidence appeared in 10/12 soft and 12/12 ordinary CL1909 releases. All ten readable softer offers stayed below cutoff. Among 46 readable CL1916 offers only one fell below cutoff. On CL1916 the optical action raised mean jerk per speed from 448/457 to 530/530 on constant and speed-dependent responses. It lost seven prior rehearsal pairs on each material. CL1909 soft vs ordinary is where choosing the right response matters. The single extra soft opening over unconditional recovery came with 1 vs 16 rapid measured turns on the soft set. No robust advantage on all setups.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/early_recoil.py) · [Tests](../../tests/test_early_recoil.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.early_recoil_score
.venv/bin/python -m pytest -q tests/test_early_recoil.py
```
