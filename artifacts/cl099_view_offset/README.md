# CL099 · One visible impact can repair a displaced wrist camera for another grip

[Protocol](PROTOCOL.md) · [Camera intervention](../../scripts/continual/view_offset.py) · [Replay](../../scripts/continual/view_offset_score.py) · [Decisions and results](results.json)

The camera moved 6 mm along the nominal viewing axis while the racket and camera orientation changed between starts. Each of 16 unmodified RGB images exactly reproduced CL088. Only the launching wrist view changed. All 64 full simulated trajectories in [CL088](../cl088_grip_switch/README.md) were checked again. The player selects one using the wrist image and its own earlier measurements. As in CL088, two external cameras then track play. The same trajectories recur in each condition.

| Learner | Original | Forward | Back | Forward then return | Back then return |
|---|---:|---:|---:|---:|---:|
| Shared offset |20 / 3|20 / 3|19 / 4|15 / 4|18 / 4|
| Frozen |20 / 3|10 / 10|6 / 11|14 / 6|12 / 7|
| Append examples |20 / 3|19 / 4|13 / 6|12 / 6|16 / 4|
| Cold |19 / 4|19 / 4|19 / 4|11 / 7|15 / 5|
| Reset |15 / 6|15 / 6|15 / 6|15 / 6|15 / 6|
| Reversed update |15 / 6|15 / 6|14 / 7|13 / 6|18 / 6|
| Wins only |20 / 3|20 / 3|17 / 5|16 / 4|15 / 6|
| Faults only |20 / 3|19 / 4|19 / 4|15 / 4|17 / 5|

Cells give total returns / immediate failures. The shared offset is the last observed log angular area minus the CL087 median for the direction estimated from the outgoing ball and the arm's pose. Apply the same offset before looking up either direction. Missing matches start uncorrected and can learn during the game. All learners update only from their own selected experience.

**A transfer from failure.** With the camera back, a wrong negative decision lost the first opening. Its optical departure indicated positive twist. The resulting −.121 offset let the arm recognize the next, negative grip and score one return. Without the first write it would have reset and lost the next opening. The forward condition also saved the second opening after a successful first measurement. Seven opening wins were gained and none displaced in each direction against frozen. Against appending examples the backward direction passed with two openings and six returns gained. Forward gained only one of each, entirely from the second opening. The two-direction criterion failed. No tuning.

In the return conditions the original camera was restored for the final four starts without a signal. Following the forward displacement, the stale offset lost the first restored opening. In that round the learner scored three vs five without the switch. After the backward displacement, a reset changed the first restored trajectory, with seven returns across the round. This does not establish general retention. Cost 34.66 CPU seconds for images and 10.79 for the audit and replay.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional re-rendering updates the timing records
# for k in 0 1 2 3; do .venv/bin/python -m scripts.continual.view_offset "$k"; done
.venv/bin/python -m scripts.continual.view_offset_score
.venv/bin/python -m pytest -q tests/test_view_offset.py
```
