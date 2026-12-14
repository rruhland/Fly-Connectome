# CL016 · A simpler first movement beat the learned compensation

[Protocol](PROTOCOL.md) · [Controller and public replay](../../scripts/continual/velocity_feedback.py) · [Results](results.json)

[CL015](../cl015_first_contact/README.md) showed the wrist-only table-timed approach could reverse direction before its first contact. Starting when the original controller has a flight estimate, take the vertical speed it requests and move the joint reference by that much per tick. Apply this until one tick after the initially forecast impact and return to the oscillator. The ramp uses the surveyed starting geometry, projects onto the existing pitch direction and retains the 0.35 normalized command bound. It changes a transient in the supplied bounce skill.

The learned variant also predicts one-step encoder displacement from recent joint change and target error. It applies a bounded scalar correction to the ramp using that prediction. Carry uses [CL001](../cl001_joint_response/README.md) public observations of both table wins and faults and updates from the prior transition. Frozen keeps the table response weights. Cold starts with no table response fit. Each adaptive model starts with the same precision. The original oscillator, sensors and other movement components remain common. Frozen here refers to this motor estimator only.

| Lead or first movement | Native rise | Load | Lower gain | Both | Mean absolute error from 120 mm |
|---|---:|---:|---:|---:|---:|
| Table timing | 224.8 | 221.9 | 221.7 | 194.7 | 95.8 |
| Fixed 50 ms | 172.3 | 178.7 | 161.3 | 155.3 | 46.9 |
| Ramp | 132.8 | 131.6 | 126.6 | 124.3 | **8.8** |
| Ramp plus carry | 153.6 | 156.5 | 152.6 | 152.3 | 33.8 |
| Ramp plus frozen | 142.2 | 142.3 | 137.1 | 135.0 | 19.2 |
| Ramp plus cold | 156.1 | 179.4 | 170.7 | 161.1 | 46.8 |

All values are mm. The first command differences from carry occurred before contact. Only one launch was used across all conditions. Each new 36-tick recording had exact public command reconstruction, independent native replay and a verified first rise. Historical controls came from [CL006](../cl006_compact_drop/README.md). The small ramp advances to a [fresh comparison](../cl017_compact_switch/protocol.json). Adaptation was worse than the fixed table response and the ramp alone. No credit for acquired cross-task control or sustained performance.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional native capture
# .venv/bin/python -m scripts.continual.velocity_feedback run
.venv/bin/python -m scripts.continual.velocity_feedback report
.venv/bin/python -m pytest -q tests/test_velocity_feedback.py
```
