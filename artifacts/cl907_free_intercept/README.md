# CL907 · Earlier joint motion changed what the practice teacher could reach

[Protocol](PROTOCOL.md) · [Teacher](../../scripts/continual/free_intercept.py) · [Native trials](../../scripts/continual/free_intercept_trials.py) · [Audit](../../scripts/continual/free_intercept_score.py) · [Results](results.json) · [Tests](../../tests/test_free_intercept.py)

**The teacher with measured joint speeds recovered nine prior failures across all five heights.** One of those, 4491, previously missed the paddle. Four complete misses remained. [CL595](../cl595_miss_vector/README.md) also recovered 4491 with a much larger search and future evidence. This screen used the initial forecast and no simulator outcomes in the solve. It qualifies as a source of demonstrations. The motion solver is an offline teacher.

## What the earlier body taught

For each of 122 approaches on CL488 online, take absolute encoder displacement over five cycles divided by five within the approach up to the rounded forecast. Pool both directions and successes and failures. The 95th percentiles were .0443, .0265, .0211, .0500 and .0451 rad per cycle. The command interface allows .0698 for every axis. These empirical values depend on what earlier play attempted. They are a prior on usable motion, with no guarantee of estimating physical maximum speed.

Fit two five-joint rates, the contact time up to six cycles either side of the forecast plane, and flight duration. Integrate a short acceleration ramp, steady travel, a blend into the striking rate and a smooth stop. Model the ball near the plane with drag and gravity. Use the learned TT1065 optical body and CL159 offset, moving face velocity including rotation, and a simple collision model to favor central hits and a playable return. The objective supplies a central landing preference. Each of twelve initial guesses gets 22 damped least-squares iterations with numerical probes of the approximate model. Send the best movement once. No backpropagation, native search, teacher access to the future flight or input from the rolling command sequence. The identical solve with interface speed bounds controls for the optimization itself.

## Native interventions

Reuse the 93 CL510 public cue states from 24 development games. Run each fixed sequence at original, −1, +1, −.5 and +.5 mm initial ball height. A five-height win requires the same movement to return legally at every height. The earlier controller retains its historical revision based on later packets. These individual interventions leave the next shot untested. CL514 found the native table bounce can amplify a 1 mm shift substantially.

| Method | Contacts | Legal | Three heights | Five heights | Nominal saves / losses | Command variation | Turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL486 rolling | 88 | 69 | 64 | 62 | 0 / 0 | 3.53 | 464 |
| Interface bounds | 86 | 63 | 49 | 48 | 9 / 15 | 3.06 | 71 |
| Measured bounds | 89 | 79 | 72 | 70 | 15 / 5 | 2.96 | 129 |

The nine rescues compare with nominal faults. Five original five-height wins were displaced. The net five-height gain also includes nominal wins that became more robust. Variation is mean summed absolute change within the full proposed 46-cycle rate sequence. Turns count adjacent joint command products below −.00001. Neither measures realized motion after early termination or during recovery.

The verifier rebuilt proposals and costs from public inputs and checked command summaries. All original nominal contacts and awards reproduced. Recorded CPU 72.56 seconds. In a disposable checkout with the existing native environment, set PYTHONPATH=.:src, single-thread BLAS, MUJOCO_GL=egl and PYOPENGL_PLATFORM=egl, then run the commands below. Timing fields change on rerun.

```sh
python -m scripts.continual.native_batch free_intercept_trials 0 1 2 3
python -m scripts.continual.free_intercept_score
```
