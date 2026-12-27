# CL1898 · Can a single view of the paddle warn of lost starts?

**All eight missed high starts returned and six became powered lifts.** The simulated camera was re-aimed once in three of six groups. At the original drop heights the score held, with one more measured rapid turn. On 96 other stationary setups, moving the camera back as well as aiming it remained more effective. This is a useful warning to check a saved picture. Keep the player and setup instructions unchanged.

![Paired high arrivals and 96 additional views](coverage.png)

## Review a saved side picture

[Offline command](../../scripts/continual/aim_margin_review.py) for a raw, unscaled 640 × 480 side view. Assumes a dark paddle with red rim, 152 mm diameter and roughly 540 px focal length. Prints an approximate vertical span, a warning about possible cropping, or an abstention. No camera or arm connection, release decision, or confirmation of safety. [Example simulated still](../cl1198_frame_space/0-before.png).

```sh
.venv/bin/python -m scripts.continual.aim_margin_review artifacts/cl1198_frame_space/0-before.png
```

Compare with [CL1189](../cl1189_held_frame/README.md) for checking actual held views from both cameras. A high hold can be missing from the visual record even with the paddle in view. This program cannot infer physical release height, lens calibration, finger clearance or the condition of the wrist view.

## Responsive play

From the first saved pre-release frame in each original group take the paddle center's distance to the top in units of apparent paddle radius. Estimate whether there is room for a center at 330 mm above the paddle plus two ball radii. The estimate was 309, 394, 293, 398, 300 and 393 mm across groups. Only flag a shortfall. Simulate the same manual change across the next four drops including arm changes. Aim for 380 mm subject to a 400 pixel center and a 10° cap. Simulated angles 7.95°, 9.06° and 7.80° include a sampled ±.55° error. One more adjustment in the hold group. Extra historical observation, no additional movements in the learner. The player never receives the camera angle or placement. The six groups were already known when designing the rule. These are matched development cases.

| Height and view | Starts / 24 | Powers 45 / 50 mm | Timing floors | Openings / pairs |
|---|---:|---:|---:|---:|
| Original height, unchanged | 22 | 9 / 5 | 5 / 5 | 8 / 1 |
| Original height, re-aimed | 22 | 9 / 5 | 5 / 5 | 8 / 1 |
| +80 mm, unchanged | 14 | 9 / 7 | 8 / 7 | 6 / 3 |
| +80 mm, [wider](../cl1894_wider_table/README.md) | 18 | 11 / 9 | 10 / 9 | 8 / 3 |
| +80 mm, re-aimed | 22 | 15 / 13 | 14 / 13 | 12 / 3 |

All Ready prefixes matched. Only changed groups were [re-rendered](../../scripts/continual/aim_margin_render.py). [Verification](../../scripts/continual/aim_margin_score.py) checked the original and changed visual and mechanical records. Four no-drop controls at each height stayed idle. At +80 mm the number of joint ball and paddle detections through the release read rose from 208 to 315 of 342 frames. New powers on 188403, 10, 11, 12, 18 and 20, each retained over all thirteen timing shifts at 45 mm. Still three extra after omitting the best group. No previous power lost. No extra pairs, no triples. Median .5 vs zero. 188408 and 188414 remained inactive.

**Motion matters.** At original height 22 jointly active runs, common 15.13 s. Five-axis measured / issued rapid turns 7 / 6 → 8 / 9, measured speed 19.81 → 19.42 degrees per second, jerk per speed 439 → 448, complete 500 ms travel .219 → .223°. At +80 mm over 14 jointly active runs, common 10.73 s, turns 9 / 12 → 9 / 13, speed 20.00 → 19.96, jerk per speed 415 → 413 and complete 500 ms travel .686 → .715°. The lower set failed the rapid turn test.

## Stationary views on 96 other installations

[Supplement](SUPPLEMENT.md) · [Renderer](../../scripts/continual/aim_margin_static.py) · [Results](stationary.json.gz). Low 210–260 mm and high 310–350 mm. Require detected paddle, ball with margin at the top and both finger edges at both heights. Adding wrist detection did not change the complete counts.

| Placement | Both heights |
|---|---:|
| As placed | 26 |
| One-sided margin estimate | 46 |
| [CL1198](../cl1198_frame_space/README.md) | 43 |
| CL1198 upward only | 47 |
| [CL1200](../cl1200_frame_fit/README.md) angle and distance | 70 |

The new estimate warned on 56, including two that already worked. Of the 29 without a warning, five failed. Eleven abstentions, none complete. The change kept all 26 original successes but lost five vs CL1198 and gained eight. It did not pass the comparison. A framing check alone cannot guarantee that a release can be seen. CPU 177.31 s generation, 74.16 s grading and 36.37 s stationary views.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/aim_margin.py) · [Tests](../../tests/test_aim_margin.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.aim_margin_render 0
.venv/bin/python -m scripts.continual.aim_margin_render 80
.venv/bin/python -m scripts.continual.aim_margin_score
.venv/bin/python -m scripts.continual.aim_margin_static
.venv/bin/python -m scripts.continual.aim_margin_plot
.venv/bin/python -m pytest -q tests/test_aim_margin.py
```
