# CL111 · The grip change accounts for most opening losses on this roster

[Protocol](PROTOCOL.md) · [Native games](../../scripts/continual/opening.py) · [Command and score audit](../../scripts/continual/opening_score.py) · [First comparison](first.json) · [All scores](results.json)

Reused the [CL110](../cl110_live_windup/README.md) ordinary schedule. All configurations keep the stand, TT2051 on every stroke, two external views, ordinary recovery and the same opponent. The switched group uses four twists and learns a wrist correction from visible departures. Both zero-twist controls use a fixed acquired motor with zero wrist adjustment. The first comparison recovered six openings, passing the threshold for adding the longer control.

| Grip | First playable return | Total | Median | Shallow earned | Deep earned | Opponent legal replies |
|---|---:|---:|---:|---:|---:|---:|
| 98 mm switched with online wrist memory | 9/16 | 13 | 1 | 3/10 | 1/3 | 13/13 |
| 92 mm original | 15/16 | 22 | 1 | 3/17 | 4/5 | 22/22 |
| 98 mm zero twist | 14/16 | 25 | 1.5 | 6/19 | 4/4 | 23/25 |

The first playable ball, camera estimate and trigger time matched on every start. The original setup restored openings 13411, 12141, 9605, 8384, 2785 and 3880 without losing any. The longer zero-twist setup restored all of those except 13411. Both lost 11598. The two zero-twist configurations differed in length, mass distribution and resulting joint observations. They used the same motor, and the commands differed slightly. The switched comparison combines twist and feedback. It cannot attribute the five lost openings at equal length solely to learning. The groups of four twists have distinct launch assignments. No ranking of twists follows.

The [earlier nominal stand pilot](../cl048_live_stand/README.md) had 12/12 opening wins and 9/21 earned. The 92 mm control here won only 2/13 higher replies despite 15 opening wins. Return rate on higher and shallower follow-ups remains the main nominal limitation. After the first change, reactive responses differ and later shots cannot be paired. These are development comparisons, with no online qualification claim for the fixed controls.

## Opponent misses and counting

The 98 mm zero-twist condition had two legal arm shots clipping edges. On 12141 the table contact location was y = 1.369 m near the end. On 8384 it was x = .762 m near the side. The defensive record for each had zero available windows, no selected target and no rival contact. Both shots immediately descended after separation. The physical response rate was 92%, below target. Count both as misses. The point following 12141 lost immediately, preserving a final score of one. After 8384 the next serve added nothing, the next legal arm shot raised the score to two and a later arm failure ended the streak. Two unusable initial feeds before 4383 earned no credit. Each condition had 16 completed arm failures.

The four groups each had four starts. We verified native game credit and regenerated 1,278 active controls for the stock arm and 1,418 for the longer handle. The two additional conditions took 93.05 and 84.43 recorded game CPU seconds. The audit uses archived native event streams and public command regeneration. The new controls have no second independent physics replay. All trials were simulated.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# On empty case folders run the stock group first, then long once the criterion passes
# for slot in 0 1 2 3; do .venv/bin/python -m scripts.continual.opening "$slot" stock; done
# .venv/bin/python -m scripts.continual.opening_score first
# for slot in 0 1 2 3; do .venv/bin/python -m scripts.continual.opening "$slot" long; done
.venv/bin/python -m scripts.continual.opening_score
.venv/bin/python -m pytest -q tests/test_opening.py
```
