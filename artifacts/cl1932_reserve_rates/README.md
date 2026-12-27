# CL1932 · Train recovery on its actual preparation

**The stronger opening can precede three lifts, at a trade in pairs.** On [CL1916](../cl1916_recognize_motion/README.md) camera histories the recovery trained after this opening earned six triples. Five survived all 13 timing perturbations within ±10 ms. Keeping the Ready observer fixed within each drop earned eight triples. There is no consistent benefit from updating it on these records.

[Practice](../../scripts/continual/reserve_rates_fit.py) · [Evaluation](../../scripts/continual/reserve_rates_score.py)

Start with [CL1926](../cl1926_impact_coverage/README.md) and update after the first visible response as in [CL1929](../cl1929_early_recoil/README.md). Under .58 or when missing, keep the stronger preparation. For other rebounds train the response with a direct term for issued position, encoder error and the estimated initial rebound speed relative to the blade. Compare the same fit after the original preparation and moving those weights to the new one. Practice uses the first four of six CL1902 releases per setup, both laws and simulated grades. Reissue on existing rehearsal camera histories, preserving nonpitch movements and expiry and recomputing encoder feedback. Prior bounce practice.

| Preparation and recovery | CL1909 soft / ordinary | CL1916 powers / pairs / triples | CL1925 powers / pairs / triples | CL1916 / CL1925 rapid measured turns |
|---|---:|---:|---:|---:|
| Rehearsal | 1 / 15 | 75 / 27 / 0 | 70 / 25 / 0 | 32 / 16 |
| Broad only | 5 / 12 | 48 / 0 / 0 | 48 / 2 / 0 | 36 / 26 |
| Broad then CL1929 | 5 / 13 | 67 / 19 / 0 | 76 / 29 / 1 | 41 / 50 |
| Original plus own recovery | 1 / 14 | 81 / 27 / 6 | 89 / 33 / 11 | 77 / 105 |
| Broad with recovery from original | 5 / 13 | 66 / 17 / 1 | 77 / 30 / 1 | 31 / 44 |
| Broad plus own recovery | 5 / 12 | **72 / 18 / 6** | **77 / 28 / 4** | 31 / 28 |
| Same, fixed after Ready | 5 / 12 | 74 / 18 / 8 | 74 / 27 / 2 | 25 / 22 |

The current readout retained the five soft openings. On eight later CL1902 constant drops it earned eight powers against 13 with rehearsal. On CL1916, timing floors were 64 / 59 at 45 / 50 mm against 72 / 64 for rehearsal. At similar speed jerk per speed increased from 453 to 517. On the [CL1925](../cl1925_switch_evidence/README.md) setups, the same readout retained 45 openings, gained two robust triples, scored timing floors 68 / 62 against 65 / 60 and increased jerk per speed from 439 to 530. The stronger first movement and continuation are linked. Keeping that first movement and refitting the second stage helped triples, but did not recover the prior pairs or smoothness. Do not advance to live use.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/reserve_rates.py) · [Tests](../../tests/test_reserve_rates.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.reserve_rates_fit
.venv/bin/python -m scripts.continual.reserve_rates_score
.venv/bin/python -m pytest -q tests/test_reserve_rates.py
```
