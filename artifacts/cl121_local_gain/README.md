# CL121 · One-command forecasts learn faster when the table bank is empty

[Protocol](PROTOCOL.md) · [Response model and scorer](../../scripts/continual/local_gain.py) · [Window errors](results.json)

After CL117, shorten the horizon to the one command known at decision time. Learn a gain for previous angular increment and target error from 32 nearby movements per joint. Neighbors use the size and direction of those quantities and target change on a continuous scale. The learner reads and updates on quantized encoders and the commanded setpoint. Each of eight simulated CL017 drops starts independently. The four releases recur across two sets of physics. Grading uses the following unrounded encoder reading.

Mean absolute angle errors in mrad. Early covers the first five commands from tick six. Later covers the last 60 of 120. The same five joints are included in every mean.

| Learner | Changed first | Early | Later | Native first | Early | Later |
|---|---:|---:|---:|---:|---:|---:|
| Table then continue | 1.019 | .782 | .791 | 1.111 | .702 | .735 |
| Frozen table | 1.019 | .795 | 1.475 | 1.111 | .705 | 1.371 |
| Cold local | .697 | .854 | .441 | .805 | .823 | .369 |
| Table wins then continue | 1.043 | .776 | .751 | 1.155 | .702 | .688 |
| Table faults then continue | 1.070 | .824 | .640 | 1.269 | .755 | .601 |
| Global CL001 | 1.988 | 1.408 | 1.095 | 2.468 | 1.487 | 1.107 |
| Cold global | .697 | .749 | .585 | .805 | .725 | .547 |
| Half response | .697 | .755 | .740 | .805 | .723 | .717 |
| Reference | 1.293 | .839 | .761 | 1.254 | .723 | .643 |
| Stationary | 1.610 | 1.211 | 1.437 | 2.262 | 1.272 | 1.437 |

**Stop pooling experience across the two settings.** The prior helped relative to cold local in the first five on average. It hurt on command one and later. Removing some prior transitions helped. The 142 table attempts contributed 1,279 transitions from wins and 901 from faults. These unequal samples cannot establish that one outcome type is better. Mean error on the 60 rapid table probes moved from 1.503 mrad before to 1.501–1.503 after. The replay cost 9.65 CPU seconds. [CL122](../cl122_pose_context/README.md) tests whether a separate memory for unfamiliar postures can protect newly acquired skills.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.local_gain
.venv/bin/python -m pytest -q tests/test_local_gain.py
```
