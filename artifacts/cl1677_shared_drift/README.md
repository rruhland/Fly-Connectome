# CL1677 · Learning which way the ball drifts

**A better prediction still gave worse decisions.** On 19 later gentle flights the historical mean reduced mean absolute lateral velocity error from 39.25 to 26.04 mm/s compared with predicting zero. Weighting opening choices by the past drift distribution cost one powered hit on either actuator assignment. Stop this version before active play.

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/shared_drift.py) · [Results](results.json.gz)

Measure the slope of lateral position in distinct public samples during the first rise, 28–160 ms after the predicted low. Require at least 30 ms between endpoints. Add this observation to the installation history only after the current attempt. Weight the 56 practice examples at the next activation by an empirical Gaussian mixture with width 60 mm/s and a 6% uniform component. Keep the learned value readout at revision. Camera histories and stop times are held fixed. The two controllers are [CL1667](../cl1667_motor_recourse/README.md) and [CL1675](../cl1675_contact_span/README.md). The two response assignments reuse the same launches.

| Later observed flights | Zero | Prior mean | Latest | Reversed mean |
|---|---:|---:|---:|---:|
| CL1668 gentle, 19 | 39.25 | 26.04 | 29.86 | 64.27 |
| CL1652 changing spin, 18 | 108.94 | 117.62 | 104.40 | 163.74 |

Mean absolute error in mm/s. No resubstitution of a drop into its own prediction. Scores below use each player's own response history. Each column pair gives normal and exchanged arm results on 24 drops per panel.

| Opening evidence | Gentle flex | Changing flex | Gentle span | Changing span |
|---|---:|---:|---:|---:|
| Erased | 35 / 30 | 24 / 25 | 34 / 30 | 22 / 23 |
| Distribution | 34 / 29 | 24 / 25 | 34 / 30 | 22 / 23 |
| Reversed | 33 / 28 | 24 / 24 | 34 / 30 | 22 / 23 |
| Mean or latest | 34 / 29 | 24 / 25 | 34 / 30 | 22 / 23 |
| Ignore trim | 35 / 30 | 24 / 24 | 34 / 30 | 22 / 23 |
| Ignore trim and add distribution | 35 / 30 | 23 / 24 | 34 / 30 | 22 / 23 |
| Current slope in hindsight | 35 / 30 | 24 / 24 | 34 / 30 | 22 / 23 |

Even access to the actual future slope for this weighting rule was insufficient. The archive includes shared incoming state controls, changed commands, per-drop minima at −10/0/+10 ms and initial, changed and restored scores. The test concerns value weighting with this action library. Different feedback after the first departure could still use these observations. Recorded CPU cost 5.98 seconds.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.shared_drift
```
