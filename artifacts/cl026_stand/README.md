# CL026 · Low shots on a simulated outboard stand

[Plan and rejected fixture](PROTOCOL.md) · [Clearance](../../scripts/continual/stand_clearance.py) · [Simulation](../../scripts/continual/stand.py) · [Analysis](../../scripts/continual/stand_score.py) · [Results](results.json)

**Setup.** At 110 mm rearward and 60 mm down from the original clamp, the rotating shoulder penetrated the table in every archived start. The first implementation also gave the support a new name that omitted the pedestal from the arm clearance check. Discard that run. Preserve TT29's support body name, require the pedestal in the native collision pairs and move the base back by another 20 mm. The minimum shoulder clearance at the 181 sampled pan angles improved from −5.79 to +14.20 mm. Every initial state passed the standard TT29 penetration check on this second setup. See [rejected](rejected.json) and [corrected](clearance.json) distances. This fixed simulated pedestal has no real mounting, fastening or load validation.

**Replay.** Retain the 34 historical ball and actuator states. Translate the welded paddle together with the arm and verify grip and blade poses. Use a separate TT37 arena for isolated native practice since the TT256 reach atlas belongs to the original fixture. No new opponent, camera acquisition, recovery or streak is tested. Public readouts see the original optical onset. For the adapted readout, forecast a plane 130 mm farther back, then add 60 mm to height in the arm frame. Keep the bounce plane in world coordinates. Use the original TT2051 residual followed by 63 matched TT2032 ramps per approach. The diagnostic teacher alone uses actual future flight with a geometric posture and clock. The CL025 spare-travel screen found a candidate in all 34 cases at the corrected offset. Reuse CL024's original ramp comparison and ±1 mm sensitivity test.

| Later 20 low shots | First attempt legal | First survives both shifts | Any of 64 legal | Any survives both | Any survives with nominal face contact |
|---|---:|---:|---:|---:|---:|
| Original clamp | 5 | 3 | 7 | 3 | 2 |
| Stand with original commands | 17 | 15 | 19 | 18 | 18 |
| Stand with shifted forecast | 14 | 13 | 18 | 17 | 17 |
| Stand with diagnostic teacher | 12 | 11 | 12 | 11 | 11 |

**Retain the simpler control for a broader check.** Every one of the 17 first-choice returns on the stand met the nominal face criterion. First-choice gains came with losses. Both nominal and paired comparisons gained thirteen and lost one. Of the earlier 14 practice arrivals, the unchanged controller returned 13 on the stand and 2 on the clamp. The combined placement change and the removal of the clamp are confounded here. These results establish neither a better learning algorithm nor feasibility of transferring this mounting solution to a real arm.

Neither forecast adjustment nor teacher improved by two paired cases over original commands on the stand. Stop menu expansion. On the stand with original commands, fixed, coverage and frequency order all solved 19 by six with 17 stable first wins. No order met the acceleration criterion. Full 64-entry comparisons count availability in hindsight only. For the corrected setup 7,904 native trials took 113.96 CPU seconds. Geometry took 66.98 and the two clearance checks 27.27. The invalid first setup cost another 17.17.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional regeneration, each in its own process
# .venv/bin/python -m scripts.continual.stand_clearance --rejected
# .venv/bin/python -m scripts.continual.stand_clearance
# .venv/bin/python -m scripts.continual.stand_windows
# .venv/bin/python -m scripts.continual.stand
.venv/bin/python -m scripts.continual.stand_score
.venv/bin/python -m pytest -q tests/test_stand.py
```
