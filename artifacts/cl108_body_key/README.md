# CL108 · Switching the motor lookup did not recover the lost returns

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/body_key_capture.py) · [Native interchange](../../scripts/continual/body_key.py) · [Recount](../../scripts/continual/body_key_score.py) · [Results](results.json)

On [13 paired first replies](../cl107_live_recovery/README.md), TT2051 used the same camera estimate, grip correction and deadline. The lookup also uses the current joint angles. We supplied either posture to this lookup while executing from either actual native starting state with its own references and velocities. Replaying the diagonal reproduced nominal hits and awards. The two off-diagonal tests use another trajectory's joint reading and are diagnostic only.

| Executing from | Lookup posture | Contact | Legal | Legal at nominal and ±1 mm | Legal across nine |
|---|---|---:|---:|---:|---:|
| Ordinary | Ordinary | 9 | 6 | 4 | 2 |
| Ordinary | Common | 9 | 6 | 2 | 2 |
| Common | Ordinary | 6 | 0 | 0 | 0 |
| Common | Common | 6 | 0 | 0 | 0 |

The median maximum kernel similarity to practice dropped from .840 to .309. The median norm of the change in the ten learned parameters was .385. Despite the change, the six nominal wins stayed on exactly the same arrivals with either input from the ordinary body state. None transferred to the prepared state. Stop refitting the posture lookup alone. The test leaves joint angle, speed, reference and load effects coupled.

**Time to reverse.** An independent review proposed a warning from the reference and the prescribed movement. For each joint, compute travel to the clamped starting position of the rate ramp at the maximum permitted command. Subtract the controls available before the ramp. Keep positive deficits only when approach to that starting position would go against the requested strike rate. Weight by squared strike rate and flag at one control of average delay.

The exploratory CL106 check found nonpositive paddle speeds along the forward normal on 52/57 flagged shallow interior contacts and 21/391 others. In this direct player the different five-control ramp and joint-specific lead flagged six prepared movements including four of six displacements, and zero ordinary ones. Median absolute elbow tracking error near the target tick was .258 radians on the prepared player and .217 ordinarily. The warning is specific to an action and starting state. It cannot account for the ordinary misses here. [CL109](../cl109_windup/README.md) tests earlier public preparation.

Capture and 112 native evaluations cost 109.74 CPU seconds. All height shifts are at ordinary onset. Count complete arrivals as the unit of evaluation.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# To regenerate in a clean artifact folder
# for slot in 0 1 2 3; do .venv/bin/python -m scripts.continual.body_key_capture "$slot"; done
# .venv/bin/python -m scripts.continual.body_key
.venv/bin/python -m scripts.continual.body_key_score
.venv/bin/python -m pytest -q tests/test_body_key.py
```
