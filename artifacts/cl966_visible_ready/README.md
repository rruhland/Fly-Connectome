# CL966 · The held view predicted five of six missed releases

[Protocol](PROTOCOL.md) · [Reconstruction](../../scripts/continual/visible_ready.py) · [Results](results.json) · [Tests](../../tests/test_visible_ready.py)

**All six CL965 misses had evidence of a descent with one support edge unavailable.** While still stationary, the most recent lock already lacked a usable edge on five. No successful release had this warning at nominal time zero. This includes 96428, one of the two new losses from changing Ready. The other, 96403, lost the second edge on its last lock after nominal zero. In the matched reset arm the warning caught all four misses with zero false warnings at nominal zero.

| Evaluation relative to nominal release | CL965 warned misses / false warnings | Reset warned misses / false warnings |
|---|---:|---:|
| −200 ms | 5 of 6 / 0 | 4 of 4 / 1 |
| −100 ms | 5 of 6 / 0 | 4 of 4 / 1 |
| 0 ms | 5 of 6 / 0 | 4 of 4 / 0 |

On 96410, 96414 and 96428, both edges were visible together at an earlier lock before the warning. On 96402 and 96407 they were never visible together in that interval. At 96403, nine of ten earlier locks had both. A warning can diagnose setup. It cannot authorize play. The evaluator knows nominal release time, the actor does not. [CL967](../cl967_edge_history/README.md) checks earlier observations as a possible mitigation.

Re-render the two histories per room, including four held controls each. Check every image detection against the saved history through the original permission or 300 ms of nonactivation. Earlier writes and release checks match. Familiar simulated starts only. Run `python -m scripts.continual.visible_ready` with CL964 dependencies. 71.13 Python CPU seconds excluding Node.
