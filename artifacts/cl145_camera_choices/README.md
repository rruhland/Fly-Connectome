# CL145 · Public camera feedback for five ways of returning a serve

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/camera_choices.py) · [Checks](../../scripts/continual/camera_choices_score.py) · [Results](results.json)

Replayed 80 distinct archived starts from launch under each of five direct TT2051 wrist increments. The same two public external cameras and interleaved tracker observed each branch. All 400 matched CL144 nominal contact and native award. The first five outgoing packets or their absence matched every stock and all 32 CL140 signed openings, including 11 where the signed movement differed. Fifth readings were visible on 275/275 legal returns and 113/125 faults, compared with 115/125 faults for the first reading. The first replay attempt resumed recovery instead of holding zero after command 32 while waiting for the outgoing signal. A prefix assertion caught it. The final reissue corrected the wait and regenerated all rows, costing 924.77 worker CPU seconds, excluding the abandoned run.

[CL146](../cl146_landing_adaptation/README.md) and [CL148](../cl148_heading_context/README.md) use only the chosen action's camera measurement and legality for feedback. They have the same action effects available on identical archived arrivals. Other actions, simulated landings and labels remain with the evaluator. Treat these as conditional decisions at the first stroke. Changed actions alter the next opponent reply in real games.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Capture skips completed shards
.venv/bin/python -m scripts.continual.camera_choices
.venv/bin/python -m scripts.continual.camera_choices_score
```
