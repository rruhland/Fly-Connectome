# CL1425 · Check whether saved pictures yield the expected paddle observation

[Download](still-check.zip) · [Quick start](START.md) · [Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/still_check.py) · [Evaluation](../../scripts/continual/still_check_score.py) · [Results](results.json)

The reader takes the first five files from each folder in filename order. It uses the same pure image operators copied from Reactive 8, including a left rotation of the raw wrist picture. The archive includes a small model, detector, reader and ten simulated images. The extracted copy reproduced the expected example in a separate directory. Duplicate pictures, missing faces and a moving center suppress the estimate.

On all 64 CL1422 independent simulated setups, decoding the ten original JPEG packets recovered the research estimate within 1e−9°. This checks data handling. Physical lens, mounting, light and appearance remain unverified.

| Observation | Setups | Mean absolute error | Above 2° |
|---|---:|---:|---:|
| Similar to training | 47 | .87° | 3 |
| Unfamiliar | 17 | 1.11° | 2 |
| Single views differ by ≤2° | 52 | .92° | 3 |
| Views differ by >2° | 12 | .98° | 2 |

Unfamiliarity compares standardized features to the 95th percentile of nearest-neighbor distances between distinct training examples. Both checks miss three of the five large errors. Neither is a confidence guarantee. No adjustment, motion authorization, release or safety signal. See the [behavioral comparison](../cl1424_stereo_start/README.md).

Rebuild and verify with `python -m scripts.continual.still_check_score`. CPU 23.40 s excluding the example subprocess.
