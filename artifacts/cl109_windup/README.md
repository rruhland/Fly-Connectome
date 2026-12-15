# CL109 · Earlier preparation helped more than the learned corrections

[Protocol](PROTOCOL.md) · [Learning and replay](../../scripts/continual/windup.py) · [Causal recount](../../scripts/continual/windup_score.py) · [Results](results.json)

A camera packet predicting at most .15 seconds until the ball reaches y = −.45 m triggered a preliminary movement 9–11 controls before TT2051 started on every test approach. At this cue, use TT2034's optical pose and the average TT2051 motor parameters to estimate the initial posture of the five-joint stroke. Move toward it until the ordinary start. Then generate TT2051 commands as usual from current encoders and references. This differs from [CL044](../cl044_anticipation/README.md) in joint coverage, earlier cue, new launches, changed tool and a paired change to recovery.

The learner observes another estimate at ordinary onset. The prediction target is the difference between early and later windups from public observations. It is available after a miss even when the ball never comes back into view. Learn a regularized linear correction from incoming track and raw posture with a shared left/right convention. Practice used the chosen outcomes on 42 earlier CL089 approaches. Carry and frozen start with this practice. Cold starts empty and updates. Wins and faults each restrict both practice and test writes to their own nominal outcomes. Immediate uses the uncorrected estimate and is equivalent to resetting an empty predictor every time. No access to unchosen action outcomes or shifted heights.

Cells show legal / reliable. A reliable movement wins at all nine starting ball heights up to ±1 mm at the earlier cut. CL098 includes only the first earned response of each eligible start. CL107 repeats those same arrivals from the common ready pose. CL101 includes all earned responses on separate launches.

| Policy | CL098 ordinary of 13 | CL101 warm of 22 | CL107 shifted of 13 |
|---|---:|---:|---:|
| Original control | 6 / 2 | 11 / 6 | 0 / 0 |
| Immediate | 6 / 5 | 12 / 8 | 3 / 2 |
| Frozen | 6 / 4 | 11 / 7 | 3 / 2 |
| Carry | 6 / 4 | 12 / 8 | 3 / 2 |
| Cold | 7 / 5 | 12 / 8 | 3 / 2 |
| Wins only | 7 / 4 | 12 / 8 | 3 / 2 |
| Faults only | 6 / 3 | 11 / 8 | 3 / 2 |

On the 35 ordinary responses, carry gained five reliable returns and displaced one. It beat frozen by one, tied wins only and fell one short of both cold and immediate. On CL101 mean absolute windup error fell from .0397 radians frozen to .0346 carrying, while cold achieved .0345. CL098 error increased slightly vs frozen. The early cue passed its screen, the update failed. Even the best method on CL107 restored only three of six lost nominal replies. Stop this predictor. [CL110](../cl110_live_windup/README.md) tests the simple cue in complete new games.

All 48 archived cases reproduced nominal baseline awards. Native provisional and executed trajectories matched at the control boundary used to issue the stroke. These tests hold the historical optical sequence fixed and allow no changed future opposition. The nominal action is held through the perturbations. Costs were 1,876 native evaluations including control-boundary rechecks, 132.44 CPU seconds excluding imports and scoring. The runner skips completed shards. Preserve the original records when regenerating.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.windup
.venv/bin/python -m scripts.continual.windup_score
.venv/bin/python -m pytest -q tests/test_windup.py
```
