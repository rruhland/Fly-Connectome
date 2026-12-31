# CL2003 · Learn a simulator of the measured arm

A lightweight model learned how three joints actually moved on the public [Desk 65 readings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). After the first drop it beat the original fixed table model **17 times in 17 further attempts**. Weighting each reading equally, average position error fell from **3.91 to 2.47 nominal encoder counts** or about 0.22° per joint reading. This measures joint response under recorded actions. It leaves the ball, paddle deflection and behavior under changed actions unverified.

Use the first encoder position as the origin. Feed each actual issued target at its acknowledgment time. Predict one nominal 30 Hz interval after the last observed clock, with no advance knowledge of the actual next read time. Throughout each drop the open simulation is driven by the recorded commands alone. A separate copy updates after each encoder reading, available for the following attempt. Replay every interval in order, including measured prefixes from interrupted attempts.

| Predictor | All 395 | First attempt | Last eight | Around reversal | Worst single joint |
|---|---:|---:|---:|---:|---:|
| Table prior frozen or reset | 3.910 | 3.619 | 4.008 | 3.630 | 21.59 |
| Online delay and offset per joint | 2.763 | 2.667 | 2.734 | 2.909 | 16.00 |
| [CL1985](../cl1985_echo_rate/README.md) table with self-generated positions | 2.716 | 4.459 | 2.602 | 2.889 | 13.88 |
| Cold step response, carried | 3.355 | 18.762 | 2.255 | 3.515 | 32.00 |
| **Table step response, carried** | **2.465** | **3.619** | **2.311** | **2.606** | **20.03** |
| Table with distinct direction transients | 2.352 | 3.619 | 2.200 | 2.476 | 20.03 |
| Other arm's steps, distinct directions | 2.292 | 3.540 | 2.139 | 2.530 | 11.96 |
| Table coefficients updated within a drop | 2.373 | 2.736 | 2.260 | 2.531 | 16.42 |
| CL1985 corrected by each measured position | 1.094 | 1.746 | 1.003 | 1.092 | 10.31 |

The primary method wins 14/18 against each of the lag baseline and the earlier recursive method without encoder correction. Removing its single best attempt leaves mean reductions of 0.236 and 0.200 counts respectively, weighting drops equally. Most of the advantage over cold learning is in the **first attempt**. Removing it leaves only 0.101 counts of mean improvement. The cold model even leads in the final eight. The online change is much stronger evidence than the choice of starting experience. Table practice is not uniquely useful here. Reversals and peak errors remain important. The table model's 2.27 mm average local linear estimate of lift error assumes a rigid arm. It is not an observed ball or blade height.

The readout sums interpolated responses to acknowledged target increments and fits nine time samples per joint by recursive least squares. The direction variant ties the final held response and learns distinct transients. Compare [PhanAnh1001's SO-101 delay and offset baseline](https://github.com/PhanAnh1001/so101-servo-sysid-mujoco/blob/main/delay_offset_baseline.py), [Meemansa Kapur's synthetic backlash example](https://github.com/MeemansaKapur/so101-sysid) and [an independent identification pipeline](https://github.com/dybia16/so101-sysid-and-data-pipeline). The delay comparator here uses past observations only. No delay constant was borrowed from another robot.

These development records were already available to the project. Evaluate a new user setup separately. To reproduce, ensure the pinned real-bouncing Git object is locally available and use the published CL1985 numeric prior and [forecast histories](history.json.gz). No robot, image files or additional physical recordings required.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/body_mirror.py) · [Tests](../../tests/test_body_mirror.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.body_mirror_score
.venv/bin/python -m pytest -q tests/test_body_mirror.py
```
