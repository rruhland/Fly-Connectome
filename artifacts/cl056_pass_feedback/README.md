# CL056 · When can the player learn from a miss?

[Protocol](PROTOCOL.md) · [Public measurement and evaluation](../../scripts/continual/pass_feedback.py) · [Cases](results.json) · [Tests](../../tests/test_pass_feedback.py)

A fault can be a miss or a failed contact. Giving the player the same lesson in both cases risks using a deflected or extrapolated ball position as the target. The public check uses the visible incoming path, joint readings and score through credit. On the stand it takes the [CL055](../cl055_stereo_body/README.md) translation already available before each stroke. On the clamp it uses the original body map. Native contact labels are reserved for grading.

Require a continuous smooth track through the closest observed approach, passage behind the blade, no outgoing track and at least 15 mm of extra clearance beyond the ball surface around a moving solid disk. On an accepted pass, estimate how far the blade would have to move to meet the ball face on, two controls before the observed minimum.

| Recorded earned shots | True misses | Failed contacts | No departure | Center >120 mm | Full check |
|---|---:|---:|---:|---:|---:|
| Stand, 21 | 9 | 3 | 9 + 2 | 7 + 0 | 6 + 0 |
| Higher stand subset, 8 | 6 | 1 | 6 + 1 | 5 + 0 | 5 + 0 |
| Disjoint clamp, 130 | 14 | 42 | 14 + 17 | 7 + 0 | 7 + 0 |
| All clamp, 148 | 18 | 50 | 18 + 24 | 8 + 1 | 9 + 1 |

Cells report accepted misses + wrongly accepted contacts. Awarded returns are always excluded. Clamp archives are TT2044, TT2260, TT2280, TT2290, TT1605 and TT1652. Removing the TT2280 overlapping launch IDs gives the disjoint row. These are previously studied development games.

**The check admitted enough useful examples for a small practice test.** The simple distance threshold did at least as well on both primary panels. Both checks admitted a contact in TT2280 launch 12833 leg 1 despite an apparent center distance of 121.4 mm and surface clearance of 25.5 mm. Never treat accepted misses as certain. The six stand suggestions feed [CL057](../cl057_motion_response/README.md). No player actions changed. Analysis took 0.63 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.pass_feedback
.venv/bin/python -m pytest -q tests/test_pass_feedback.py
```
