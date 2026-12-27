# CL1694 · When can an action still save the next landing?

**Lively releases ran off the face. Weaker releases mostly ran out of height.** On the 24 signed [CL1693](../cl1693_response_trial/README.md) histories, even a hindsight choice of the tested pan and roll changes earned no additional powered hit. Early changes in pitch could help, with little room remaining later.

[Protocol and external reference](PROTOCOL.md) · [Pan and roll](results.json) · [Pitch follow-up](AXES.md) · [Pitch trials](axes.json) · [Interventions](../../scripts/continual/landing_access_axes.py) · [Exploratory drift check](../../scripts/continual/landing_access_drift.py)

First reproduce the unaltered command and contact records. The evaluator additionally records crossing radius for off-face misses and then both horizontal components. Hold camera history and stop fixed. Propagate only the reference experience into the next attempt. All interventions, including changes to physical state, are offline diagnostics. These scores use the same pre-expiry definition as CL1693.

| Rebound | Offers | Powered hits | Outside 76 mm | Low rise | Low speed | Expired |
|---|---:|---:|---:|---:|---:|---:|
| .60 or .62 | 12 | 10 | 2 | 8 | 1 | 1 |
| .78 or .80 | 12 | 18 | 11 | 0 | 1 | 0 |

On the lively group, the absolute world y component alone exceeded 76 mm at every outside crossing. At the simulation fork before first contact, setting spin to zero gave 23 lively hits, setting horizontal velocity to zero gave 18 and removing both gave 24. Weak totals were nine for each. Every comparison uses the unchanged sequence of issued commands. These changes can alter earlier contacts too. There is no direct spin observation supplied to the learner.

## Availability of a better movement

Test pan and roll offsets up to 24 counts starting at public revision and again from four reads past the revised forecast. Each window has 49 distinct sequences on 23 offers, one on expired 169320. Even choosing the best per offer left both groups unchanged. This is a limited family of steering actions with approximate pan response.

Separately vary the next four requested pitch rates, together or individually. Keep direct feedback, constraints, memory on entry and later rate calculations. For each offer choose the best among 33 interventions including unchanged. The timing column chooses a **single** candidate per offer to maximize its worst result over −10, 0, +10 ms free-flight shifts. Distinct issued sequences are indexed in the data.

| When pitch changes | Weak nominal / timing | Lively nominal / timing |
|---|---:|---:|
| Original | 10 / 9 | 18 / 18 |
| Activation | 11 / 11 | 21 / 21 |
| Public revision | 10 / 9 | 21 / 20 |
| Four reads later than forecast | 10 / 9 | 18 / 18 |

The lively opportunities differ. Robust extra hits at activation were on 169313, 169332 and 169333. At revision they were on 169306 and 169332. Only 169332 was common. These upper scores assume hindsight selection for each individual film. They give no guarantee of a single useful choice across similar observations.

### Is the direction visible?

After inspecting these outcomes, check the sign of lateral movement between the first and last positive vertical speed samples received through public revision. Use no subsequent mark. All 12 lively releases had three or four such samples. That sign agreed with the y offset at the first unscored crossing on 10/12, including 10/11 outside. Both errors were on the same setup (169305 and 169306). The latter is one of only two robust revision opportunities. This descriptive comparison uses the same films that motivated it. It cannot establish which movement to make. A useful test would learn how an early change to the paddle affects outgoing drift, with the same public observations and both spin directions, then measure recovered lifts and preserved earlier wins under new coupled camera feedback. Include weak drops and recoil.

About 15.95 CPU seconds for steering and 15.65 for pitch and physical decomposition.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.landing_access
.venv/bin/python -m scripts.continual.landing_access_axes
.venv/bin/python -m scripts.continual.landing_access_drift
.venv/bin/python -m pytest -q tests/test_response_trial.py
```
