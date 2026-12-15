# CL053 · Early shoulder lift largely disappears during the stroke

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/ready_shoulder.py) · [Replay](../../scripts/continual/ready_trace.py) · [Audit](../../scripts/continual/ready_score.py) · [Results](results.json)

After every arm award the shoulder returned toward −1.05 radians until the stroke started. All opening commands, first awards, opponent contacts, incoming bounces and optical commitment ticks matched the corresponding [CL048](../cl048_live_stand/README.md) games. The auditor checked all 185 recovery controls against the issued target, logged references and native replay. Every stroke used the direct TT2051 motor with its original clock and camera observations.

| Launch | Demand | Shoulder change at onset (rad) | Blade lift at onset (mm) | Remaining lift (mm) | Native lift (mm) | First earned return |
|---|---|---:|---:|---:|---:|---|
| 5981 | High | .399 | 95 | 5 | 5 | Miss → miss |
| 4355 | Low | .716 | 227 | −31 | −30 | Win → win |
| 9006 | Low | .623 | 192 | −27 | −24 | Win → own half |
| 7627 | High | .702 | 192 | 42 | 43 | Miss → miss |

The first two blade comparisons use the TT1065 optical arm map on actual public joint readings. Remaining lift is measured at the original movement's nearest center distance, on the common clock from commitment through the last control boundary before the earlier impact or terminal event. The native check uses the actual blade position at the same time. The incoming ball positions agreed between runs throughout this interval to 1e−10 m. Outcomes and contacts use the native referee. Center distances sampled at 60 Hz are diagnostic and do not determine contact.

The default lift gained no high contact and lost a low return. Stop at four starts. Scores changed from 1, 2, 3, 1 to 1, 2, 1, 1. All five earned shots got physical replies. No additional starts were assigned. These were historical development games on the stand with the CL048 opponent limitations. Game time was 17.34 CPU seconds plus initialization. Replaying all twelve earlier stand games and these four with physical traces cost 67.38 CPU seconds.

## Miss observations

On the original twelve games all six higher replies without a racket hit passed above the blade center by 86–148 mm and toward negative world x by 29–100 mm at closest sampled approach. Four were concentrated around x = −.30 m. This is a small, selected group with a directional imbalance. Native gaps remain outside the deployed player. The next question is whether the arm can infer a signed gap from its own observations, given that the optical body model was fitted at another mount.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional regeneration in a clean direct folder
# .venv/bin/python -m scripts.continual.ready_shoulder 4
# .venv/bin/python -m scripts.continual.ready_trace original
# .venv/bin/python -m scripts.continual.ready_trace prepared
.venv/bin/python -m scripts.continual.ready_score
.venv/bin/python -m pytest -q tests/test_ready_shoulder.py
```
