# CL1924 · Which earlier movement is worth preserving?

The **independently trained** response made 81 powered lifts on 48 [CL1916](../cl1916_recognize_motion/README.md) reissues, up from 78. It retained all 48 openings. It still lost six of the rehearsal pairs and made 83 rapid measured turns against 30 on rehearsal. Keep only as a research comparison. No deployment.

[Practice](../../scripts/continual/joint_surplus_fit.py) starts from the CL1911 mixed direct rates after a visible low. It adds a learned term proportional to the last issued rate. Apply the original governor, body adaptation and limiters. On matched CL1902 constant and speed-dependent responses, give extra value to the margin of the first two powers and to a second power. Either take their average over the two laws (independent) or the poorer of each pair (paired). The latter failed to help. These are shared weights learned with equal simulation exposure and no response labels in execution.

[Reissue](../../scripts/continual/joint_surplus_score.py) uses unchanged cameras and expiry with newly simulated encoder feedback and blade motion. Original mixed scores 59 and 30 on the 32 practice and 16 later CL1902 drops. Independent scored 59 and 29, paired 59 and 30. The following table is on the separate CL1916 mixed camera sequences. Fixed freezes the paired observer after Ready. Only the broad comparison of readouts was planned. Following the independent response into a new responsive study is exploratory.

| Response | 45 mm / floor | 50 mm / floor | Pairs / on both materials | Triples / robust at 50 mm | Rapid measured / issued | Measured °/s | Jerk per speed | Travel after stop ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rehearsal | 75 / 72 | 72 / 64 | 27 / 10 | 0 / 0 | 30 / 39 | 19.77 | 469 | .233 |
| Mixed | 78 / 74 | 72 / 66 | 24 / 6 | 6 / 5 | 83 / 109 | 20.26 | 534 | .582 |
| Independent | 81 / 75 | 75 / 67 | 26 / 8 | 7 / 5 | 83 / 109 | 20.52 | 530 | .553 |
| Paired | 80 / 73 | 73 / 65 | 25 / 7 | 7 / 4 | 81 / 109 | 20.54 | 531 | .556 |
| Paired fixed | 79 / 75 | 71 / 67 | 25 / 7 | 6 / 4 | 73 / 101 | 20.59 | 531 | .580 |

Paired yielded one nominal triple on constant and six on speed-dependent. Independent gave seven on speed-dependent. Both outperform the mixed response in total on these histories while losing earlier pairs relative to rehearsal. No fourth power. The floors take the minimum per release across 13 timing changes within ±10 ms. Motion is measured on all five axes and travel over 500 ms from stop where available. The behavior after adapting within the attempt changed little compared with fixed. All readouts had prior bouncing practice.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/joint_surplus.py) · [Tests](../../tests/test_joint_surplus.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.joint_surplus_fit
.venv/bin/python -m scripts.continual.joint_surplus_score
.venv/bin/python -m pytest -q tests/test_joint_surplus.py
```
