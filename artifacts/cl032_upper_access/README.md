# CL032 · Earlier high face contact appears plausible

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/upper_access.py) · [Checks](../../scripts/continual/upper_score.py) · [Results](results.json)

On the corrected CL026 stand, the unmodified TT2051 movement missed 16 of 27 higher rapid arrivals. Fourteen of those 16 had an approximate face drive at least one tick earlier than the recorded closest approach and a clear static posture. Both other cases passed the interior geometry check then failed the travel estimate. Among all 15 arrivals where the archived clamp controller won and TT2051 on the stand lost, all 15 had an earlier screened posture.

TT2242 sampled 524,288 configurations against native no-arm paths, with a 65 mm front-face radius, no-load travel and approximate departure and joint lever constraints. At each selected speed witness the stand and arm passed TT29's static clearance tolerance. Maximum mismatch between TT1065 optical prediction and rigid simulator blade pose was 4.81 mm and 0.003 degrees for the normal. Unrestricted and earlier availability counts were identical. A witness can fail under load and absence from this sample does not establish impossibility.

Proceed to a small motor practice test. All candidate poses, clocks and normal speeds here use simulated future information, restricted to teacher diagnosis. Cost 31.93 CPU seconds.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.upper_access
.venv/bin/python -m scripts.continual.upper_score
.venv/bin/python -m pytest -q tests/test_upper_access.py
```
