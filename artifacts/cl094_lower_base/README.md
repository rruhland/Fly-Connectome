# CL094 · Lowering the support rescued low shots and displaced deep and high wins

[Protocol](PROTOCOL.md) · [Native intervention](../../scripts/continual/lower_base.py) · [Audit](../../scripts/continual/lower_base_score.py) · [Results](results.json)

**Keep the existing stand.** A further 60 mm reduction in height rescued three of the six misses below the blade with the same direct commands. The loss on other arrivals was severe. No high shot retained a reliable return.

| Arrivals | Inputs | Original reliable | Lower reliable | Added | Lost |
|---|---:|---:|---:|---:|---:|
| All | 42 | 12 | 7 | 6 | 11 |
| CL087 | 23 | 6 | 6 | 5 | 5 |
| CL088 | 19 | 6 | 1 | 1 | 6 |
| Higher forecast | 18 | 5 | 0 | 0 | 5 |
| Lower forecast | 24 | 7 | 7 | 6 | 6 |
| Deep | 13 | 8 | 1 | 1 | 8 |
| Shallow | 29 | 4 | 6 | 5 | 3 |
| Low and shallow | 15 | 2 | 6 | 5 | 1 |
| Miss below blade | 6 | 0 | 3 | 3 | 0 |

Rows overlap. **All eight earlier reliable deep returns were lost.** A different deep shot became reliable, leaving a net loss of seven. Across all 42 inputs the nominal count fell from 18 to 13. Reliable requires all nine tests between −1 and +1 mm. No mounting height is selected by shot.

**What moved.** Reissued the CL089 controls in two otherwise matching worlds. For the second, translate the base and held paddle by −60 mm in height from the CL026 stand, extending the existing change relative to the original fixture to −120 mm. The stand support ends at its new attachment height. The saved joints, velocities, encoders, opponent, incoming ball and external cameras stay unchanged. No onset failed the clearance check. This intervention cannot model an earlier recovery performed on a different support. It tests motor transfer on fixed incoming states. It is not a new game or hardware recommendation.

**Where reach improved.** Cases 2, 7 and 19 now passed directly. On the same lower mount the CL093 rehearsal also found five reliable movements for case 36. Cases 1 and 30 again had no screened target within the 76 mm radius. The rehearsal found no legal movement on #2 or #7 despite better planned geometry and a working direct movement. Both approximation and actuation limit the diagnostic. The reach criterion passed for three inputs beyond the earlier #19 witness. The direct replacement rule failed. No gain in the deployed learner follows.

The run took 89.67 worker CPU seconds for 420 native trials including the original controls, deployment actions and diagnostic alternatives. The runner skips completed jobs. The following scoring command verifies the archive without simulation.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.lower_base
.venv/bin/python -m scripts.continual.lower_base_score
.venv/bin/python -m pytest -q tests/test_lower_base.py
```
