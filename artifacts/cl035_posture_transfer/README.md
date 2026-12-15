# CL035 · A tracking prior survived the switch, but continued updates lost to freezing

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/posture_trials.py) · [Tracking model](../../scripts/continual/posture_memory.py) · [Transfer and revisit](../../scripts/continual/posture_transfer.py) · [Results](results.json) · [Exploratory analysis](limits.json)

**Stop this selection method.** On the corrected stand, practice on CL034's 27 rapid approaches preceded 83 other higher approaches from TT2052 with 42 distinct launch IDs, all disjoint from the original set. The agent chose one movement and got one encoder observation per screened shot. Alternative movements use the teacher's true flight and timing. These archived trials measure motor rehearsal, without live games or fresh launches.

For each row the first two columns give legal returns and returns surviving both ±1 mm changes. Tracking is the median norm of joint error in radians on all 83. The last column scores the original 27 again with the respective memory frozen before and after the 83. These revisits reuse inputs and do not count as further independent evidence. For reset, the first revisit is before the reset.

| Memory | First 10 | All 83 | Tracking | Original 27 paired, before → after |
|---|---:|---:|---:|---:|
| Carry | 5 / 4 | 29 / 20 | 0.114 | 7 → 10 |
| Wins only | 5 / 2 | 30 / 17 | 0.116 | 4 → 8 |
| Faults only | 5 / 2 | 28 / 16 | 0.114 | 7 → 9 |
| Reset at switch | 4 / 1 | 27 / 15 | 0.119 | 7 → 8 |
| Freeze at switch | 5 / 4 | 29 / 22 | 0.116 | 7 → 7 |
| Geometry | 3 / 2 | 31 / 24 | 0.426 | 5 → 5 |
| Simple joint speed | 4 / 0 | 34 / 16 | 0.116 | 5 → 5 |
| Latest | 4 / 0 | 25 / 13 | 0.128 | 2 → 2 |

**The prior helped.** Relative to reset, carry changed choices on 40 approaches, gained seven paired wins and displaced two. Against wins only it gained five and lost two. Against faults only it gained four and lost none. On revisiting the original approaches it gained four and lost one. Tests flip unplayed labels and corrupt all unplayed encoder readings to check that the history stays identical.

**Updating was costly.** Carry changed 26 decisions from frozen and gained two paired wins while losing four. The simpler geometry score earned four more paired wins despite much greater median tracking error. TT2051, with no geometric teacher, reached 46 / 35 in CL028. Compared with its paired wins, carry gained ten and lost 25. Even though the alternatives contained 63 legal and 56 paired solutions in hindsight, neither promotion gate passed. Do not spend more trials tuning this selector.

**Exploratory diagnosis.** [Within each arrival](../../scripts/continual/posture_limits.py), compare a stable movement with an unstable one, counting ties by halves. Give each eligible arrival equal weight. On the 56 transfer approaches with both outcomes, smaller actual joint error ranked a stable movement first 67.1% of the time, versus 58.6% by geometric score and 56.2% by peak required rate. On 15 eligible rapid arrivals the corresponding values were 68.2%, 55.7% and 63.8%. Tracking helps distinguish some actions but omits the direction and consequence of a tracking miss. Actual error is measured only after acting. It cannot be used prospectively.

All 83 approaches had candidates. The 1,205 alternatives and shifted rechecks took 1,855 native evaluations and 117.62 CPU seconds. Tests verify the first 27 decisions against CL034 without resetting at TT2260 for the continued and single-sign agents.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.posture_trials
.venv/bin/python -m scripts.continual.posture_transfer
.venv/bin/python -m scripts.continual.posture_limits
.venv/bin/python -m pytest -q tests/test_posture_transfer.py
```
