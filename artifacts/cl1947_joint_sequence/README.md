# CL1947 · A good estimate can arrive one drop late

**Keep the pre-limit motor as a specialist for research.** The main policy using realized rates failed to improve any of the three stable fitted arms. The exploratory policy trained on proposals preceding clipping gained from one to three lifts, but suffered on restoration. It is a poor general replacement. Neither test confers real-arm readiness.

[Teacher](../cl1945_startup_capacity/README.md) · [Fit and reissue](../../scripts/continual/joint_sequence_fit.py) · [Model](fit.json.gz) · [History code](../../scripts/continual/joint_sequence_score.py) · [Choices](history.json.gz) · [Additional comparison](SECONDARY.md)

Regress desired joint changes on the public horizon and elapsed activation time from the 23 active CL1909 demonstrations. At execution the distilled policies output direct pitch rates under the original limiter. They use no subsequent body correction within a drop. For the next release the selector compares the observed joint response with seven earlier models using only the first seven issued changes and eight quantized reads of the chosen movement. Start broad. Every sixth boundary resets memory. The original broad motor retains its ordinary encoder updates.

Test 24 soft and 24 ordinary CL1938 releases. The same rehearsal optics, preparation and expiry drive each alternative response. The intervention changes pitch dynamics after preparation on drops three through five. At drop six restore the original. Each row uses 48 opportunities with settling disturbances. The primary selector uses issued rates as its alternate. The [exploratory comparison](SECONDARY.md) uses pre-limit proposals. Family uses the hidden actuator label and proposal as a diagnostic.

| Arm | Broad | Issued | Proposal | Primary selector | Proposal selector | First frozen with proposal | Family |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 34 | 8 | 7 | 34 | 34 | 34 | 34 |
| Signed | 25 | 23 | 29 | 24 | 28 | 27 | 29 |
| Delayed | 24 | 22 | 27 | 22 | 26 | 26 | 27 |
| Earlier | 26 | 22 | 27 | 24 | 27 | 27 | 27 |
| Switch signed | 29 | 16 | 19 | 24 | 26 | 29 | 32 |
| Switch delayed | 30 | 16 | 18 | 25 | 26 | 30 | 31 |
| Switch earlier | 29 | 16 | 19 | 24 | 26 | 29 | 32 |

On the delayed switch the proposal selector classified **48/48 after the movement** but only chose the matching motor on **32/48 before it**. At the sixth drop across eight streams, broad earned six lifts and the selector one. On the steady delayed arm the two extra lifts also came with two displaced openings. At 50 mm it earned 20 vs 21. Without the wave, the proposal selector earned 26, 24 and 26 vs 24, 23 and 24 on the steady fitted responses, and 27, 27 and 26 vs 31 on all three switch conditions.

`correct` scores evidence after the release and `matched` scores choice before. Use `actual_omit` and `actual_lost` for comparisons against broad and issued (proposal in `alt_` analyses). For proposal and fixed controls the inherited scorer's `group`, `omit` and `lost` compare with the control itself in column two. All movement scores are development reissues. Test information available before the first request.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/joint_sequence.py) · [Tests](../../tests/test_joint_sequence.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.joint_sequence_fit
.venv/bin/python -m scripts.continual.joint_sequence_score
.venv/bin/python -m pytest -q tests/test_joint_sequence.py
```
