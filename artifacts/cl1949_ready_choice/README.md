# CL1949 · Calibration must distinguish the responses that change the action

**An opposite-direction simulated movement separated all tested original and fitted families.** This comparison was a control. The selected calibration lost ten original-arm openings. Even perfect family recognition lost some earlier wins under shifted dynamics and increased movement cost. No physical probing or change in play.

Use the [CL1947](../cl1947_joint_sequence/README.md) broad motor and exploratory pre-limit specialist. Compare seven encoder intervals after replay of ordinary preparation and three closed [CL1941](../cl1941_ready_information/README.md) excursions. The arm changes before the test movement. After 24 intervals the extra excursion has settled to the exact release origin. The simulated opening response restarts after the wait. The other motor memory and optics still come from the earlier recording. This isolates information available before acting. Grip compliance, posture history, absolute limits, optical changes and real settling remain open.

Each row averages 12 quantizer/noise repetitions on the same 48 offers with the wave. The fitted arm appears on slots three through five of switch sessions. Carry uses the last played movement's estimate. Frozen uses only the first learned probe. The reversed movement changes which transfer is distinguishable. It removes the positive initial dip, so all three fitted laws agree with each other while exposing their common response to negative increments.

| Arm | Broad | Carry | Ordinary preparation | Learned probe | Equal-effort fixed | First frozen | Opposite probe |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 34 | 34 | 31.8 | 24.0 | 23.4 | 24.1 | 34 |
| Signed | 25 | 28 | 27.2 | 28.1 | 28.6 | 27.8 | 29 |
| Delay | 24 | 26 | 25.9 | 26.9 | 26.4 | 26.8 | 27 |
| Lead | 26 | 27 | 26.3 | 29.1 | 29.4 | 29.2 | 27 |
| Switch signed | 29 | 26 | 29.9 | 26.3 | 25.9 | 26.0 | 32 |
| Switch delay | 30 | 26 | 29.6 | 26.3 | 25.9 | 25.4 | 31 |
| Switch lead | 29 | 26 | 30.6 | 27.3 | 26.9 | 26.9 | 32 |

The opposite probe got 48/48 family decisions in every panel including no-wave conditions. On the delayed switch it retained each prior opening, giving 29 vs 28 minimum lifts under ±10 ms and 24 vs 24 at 50 mm. Measured turns rose to 14 vs 12, normalized jerk to 459 vs 441 and speed fell to 19.14 vs 19.99°/s. It added about 2.04° total three-axis travel on original and 2.14° on fitted arms before each release. On stable delayed it displaced two broad openings and earned only 20 vs 21 at 50 mm. The extra preparation is absent from the play-only movement numbers. On the no-wave switches the opposite probe got 33, 33 and 32 vs broad 31, 31 and 31. This narrow simulation separates two preselected families. Test less distinct, physically plausible arm responses before inferring practical value.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/ready_choice.py) · [Tests](../../tests/test_ready_choice.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.ready_choice
.venv/bin/python -m pytest -q tests/test_ready_choice.py
```
