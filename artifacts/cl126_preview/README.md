# CL126 · Preparing the high stroke improved repeatability but cost nominal wins

[Plan](PROTOCOL.md) · [Capture](../../scripts/continual/preview_capture.py) · [Controller and trials](../../scripts/continual/preview.py) · [Scorer](../../scripts/continual/preview_score.py) · [Results](results.json)

**No preview passed the live test rule.** On 41 earlier game arrivals the adjusted preview converted six fragile or failed shots into reliable returns without losing any existing reliable return. It also lost nominal wins on 8 and 11 and gained just 40. The learned version improved on refreshed preparation in the second panel and fell behind on the first. Its one extra lower win came from treating a lower arrival as high. Giving the correct future reading early still displaced two nominal wins, so improving this projection alone is a poor next bet.

Each cell counts legal returns on the original trajectory / returns legal on all nine vertical shifts at the earlier cut. Columns share arrivals.

| Preparation before the ordinary motor | CL048 of 21 | CL064 of 20 | Higher of 18 | Lower of 23 | All of 41 |
|---|---:|---:|---:|---:|---:|
| Ordinary | 13 / 8 | 13 / 9 | 11 / 2 | 15 / 15 | 26 / 17 |
| Project once | 12 / 12 | 12 / 10 | 9 / 7 | 15 / 15 | 24 / 22 |
| Refresh | 12 / 12 | 13 / 10 | 10 / 7 | 15 / 15 | 25 / 22 |
| Online residual | 11 / 11 | 14 / 12 | 9 / 7 | 16 / 16 | 25 / 23 |
| Future reading | 12 / 12 | 13 / 10 | 10 / 7 | 15 / 15 | 25 / 22 |

The direct baseline uses CL079 on predicted high shots and TT2051 elsewhere. Start from the same native state 14 controls before that decision. The first incoming reading past y = .15 m with longitudinal velocity below −.85 m/s arrives 6–13 controls before the ordinary trigger. Project forward at 240 Hz with quadratic drag to the first control past −.49 m. For a predicted high shot, start moving toward the initial joint target of that projected high stroke. Refresh revises the target on subsequent high readings. At the ordinary trigger every version chooses the direct motor again from the actual public reading and its own reached body state. Preserve the original recovery for a predicted lower shot. The earlier measurements and regular trigger reading are held fixed across changes to the arm. These are offline native replays of isolated movements, with the future control reserved for diagnosis.

The online version fits a six-output residual with a unit ridge penalty from the first reading to the error of the projected packet at the regular trigger. Reset at each panel. Each prefix uses only earlier inputs, with no dependence on outcomes. This tests self-supervised adaptation. Branch errors increased from one to six. Mean five-joint distance to the intended high preparation pose at the trigger was 1.103 rad ordinary, .766 projected, .764 refreshed, .841 online and .755 given the future. On CL125's two rescues only 23 was recovered nominally by refresh and future. Neither was reliable.

Tape replays checked posture and references before and after generating the final commands, all baseline awards and chronological correction updates. Apply the CL125 nine-height test at −14. 1,543 native trajectories including boundary checks. Capture 245.99 and replay 69.69 CPU seconds excluding imports.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Capture and replay skip completed shards
.venv/bin/python -m scripts.continual.preview_capture
.venv/bin/python -m scripts.continual.preview
.venv/bin/python -m scripts.continual.preview_score
.venv/bin/python -m pytest -q tests/test_preview.py
```
