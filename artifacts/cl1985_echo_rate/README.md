# CL1985 · Predict the next reading across unfamiliar arms

**Use the recorded arm's own experience.** Across 18 earlier activations, continuing a response learned from another arm's steps reduced early error from 1.800 counts when reset to 1.104. A cold learner reached 1.141. The external prior matters far less than learning on this setup. Table-only experience produced the weakest frozen fit on average. No claim about preventing a miss.

Use a nine-knot cumulative response at measured time offsets plus the most recent displacement and the gap to the issued reference. Predict each next reading before seeing it. Update the three pitch estimates by recursive least squares on the completed interval only. Retain parameters and uncertainty across attempts, clearing the command history and setting a new origin. No ball measurements, outcomes, trial identities or apparatus parameters are inputs. The first prediction at each activation is part of the score. Timing uses nominal 1/30 s for the next read and elapsed timestamps of previous reads and acknowledgments.

| Acquired response and update | First five | Reactive 8 first five | Same target | All | Early lift error, mm |
|---|---:|---:|---:|---:|---:|
| Hold current reading | 2.222 | 2.317 | 1.171 | 1.548 | 2.676 |
| Continue last change | 1.870 | 1.708 | 1.289 | 1.529 | 1.427 |
| Table fixed | 2.254 | 2.048 | 1.191 | 1.536 | 1.637 |
| Table carry | 1.224 | 1.045 | .932 | 1.094 | .884 |
| Large steps fixed | 1.712 | 1.619 | .933 | 1.197 | 1.209 |
| Large steps reset | 1.800 | 1.671 | .970 | 1.217 | 1.362 |
| Large steps carry | 1.104 | 1.029 | .872 | 1.030 | .840 |
| Small steps carry | 1.154 | 1.043 | .902 | 1.054 | .880 |
| Table and external carry | 1.152 | 1.041 | .887 | 1.054 | .856 |
| Cold carry | 1.141 | 1.048 | .891 | 1.047 | .919 |

Mean absolute errors per pitch joint in nominal 4096-count revolutions. Early scores contain 90 next readings overall and 40 on the later eight. Same target covers 150. The [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) archive contains 413 readings and 395 transitions. The projected lift is a rigid approximation. Early carry from large steps put all three errors within two counts on 58/90, compared with 60 cold. The three opening errors for that transfer were 3.01, 1.03 and 1.06 per activation versus 3.27, .95 and 1.26 cold. Removing last motion and position gap gave 1.292 early and .779 mm lift error with the same large prior. Predicting joints and the height they produce rank the models differently. These public records were known to the project and excluded from acquisition.

## Acquisition sources

Use the external files only to reproduce the fit. The saved predictions and prior coefficients are sufficient for the tests. Copy into a temporary `artifacts/cl1985_echo_rate/input` directory or `/workspace/.cache/tt-data`, leaving the original recordings outside version control. [Reader and exact SHA-256 values](../../scripts/continual/echo_rate_sources.py).

- [Large steps](https://github.com/vssinghh/so101-mjlab/blob/0198799382f4d1ec72c4c3f9dfbfa25fb8fd636d/checkpoints/sysid_sts3215.json), name the local copy `so101-mjlab-f49feb12.json`. The [collection procedure](https://github.com/vssinghh/so101-mjlab/blob/0198799382f4d1ec72c4c3f9dfbfa25fb8fd636d/scripts/sysid_sts3215.py) immediately reads after each write. Use nominal 50 Hz for the 357 intervals. Exact timestamps are unavailable.
- [Small steps](https://github.com/hujunhan/so101-calib/blob/cb7899ebc79106f4c9041c9c30e3b9ed3e41dc9f/results/s1/servo_20261106_184915.npz) and [second profile](https://github.com/hujunhan/so101-calib/blob/cb7899ebc79106f4c9041c9c30e3b9ed3e41dc9f/results/s1/servo_20261106_185955_p32.npz), keep the original basenames. Use the last dense read preceding each next issue. 4,524 intervals per profile on the same setup.
- [CL1790 original](../cl1790_fresh_effort/README.md) gives 16,489 intervals, using midpoint of each 60 Hz movement as effective issue time. Rates, scale, posture and amplitude differ. This cannot establish the actual arm's electrical configuration, motion after expiry or contact behavior. The motor that issued every target in these measurements is the historical player.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/echo_rate.py) · [Tests](../../tests/test_echo_rate.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.echo_rate_score
.venv/bin/python -m pytest -q tests/test_echo_rate.py
```
