# CL744 · How much did knowing the blade help the assisted solver?

[Replay](../../scripts/continual/assumed_response.py) · [Checks](../../tests/test_assumed_response.py) · [Results](results.json)

**An assumed rigid blade gave 30 active runs through the fourth hit, against 31 with the simulated blade response supplied.** One run was gained and two were displaced. Even using one common response for both the blade and the joints gave 28. The common model displaced nine second-and-third pairs. This exploratory sensitivity analysis reuses [CL737](../cl737_crossing_room/README.md) and [CL736](../cl736_first_repeat/README.md). It tests an offline solver with access to true ball flight. It cannot establish what a direct controller can infer from cameras or learn online.

| Solver assumption | Active second | Second and third | Through fourth | Flexible through fourth | Gained / displaced through fourth |
|---|---:|---:|---:|---:|---:|
| CL736 early | 48 | 23 | 3 | 0 | 0 / 28 |
| CL737 matched opening | 48 | 40 | 31 | 13 | 0 / 0 |
| Always rigid | 48 | 38 | 30 | 12 | 1 / 2 |
| Always flexible | 48 | 39 | 29 | 13 | 0 / 2 |
| Opposite blade | 48 | 37 | 28 | 12 | 1 / 4 |
| Opposite blade on first solve only | 48 | 40 | 30 | 13 | 0 / 1 |
| Midpoint blade | 48 | 36 | 31 | 13 | 1 / 1 |
| Midpoint and nominal frequency | 48 | 35 | 29 | 12 | 0 / 2 |
| Common blade, frequency and joint response | 48 | 31 | 28 | 11 | 0 / 3 |
| Use provisional time for second hit | 44 | 32 | 29 | 11 | 1 / 3 |
| Omit shaft position | 48 | 39 | 26 | 9 | 0 / 5 |
| Target level | 48 | 41 | 23 | 9 | 0 / 8 |
| Assume .8 for requested lift | 48 | 39 | 33 | 14 | 2 / 0 |

Every comparison is against CL737 starting at the provisional first rebound with its original response model. An active hit requires local upward speed above 50 mm/s and at least 45 mm of rise. There are eight independent releases, each repeated on both blades with zero, original and reversed CL729 disturbance. All 48 histories count. The flexible column covers 24. Each gain or loss refers to a matched release, blade and disturbance. Full results include changes by release, measured and requested motion, readiness and each changed run through fourth as `[seed, flexible, disturbance, new success]`.

## What changes

Replay every original CL736 early trajectory and every CL737 assisted opening. Check both against all archived fields, including commands and collisions. Change only inputs to the assisted solve. Retain the actual plant, disturbance mechanism, original permission interval, 30 Hz clock, reference limits and nonlinear scoring. Later trajectories respond to the changed commands. No images are regenerated after divergence. The solver still knows when a contact has occurred, sees the departing ball state and solves again after impact. No solution or hidden quantity is exposed to a player.

- The blade cases replace the effective velocity gain in the linear prediction. Rigid uses zero and flexible uses .65. Swapping assumes the opposite gain, either throughout or only until the second contact. The midpoint uses .325. For always rigid and always flexible, combine the matched and swapped rows by actual blade to give a single assumed gain.
- Under the midpoint, first hold the predicted flex frequency at the nominal value, then hold the joint response at the original CL696 order too. The latter is the common model. The actual alternate configuration still has 1.27 times the frequency and exchanged shoulder and elbow responses.
- In separate checks with the original model, replace just the first lead time by the archived provisional estimate, retaining both requested outcomes. Alternatively omit the predicted shaft position from each tilt request, set the tilt target to zero while retaining its penalty, or use .8 elasticity in the lift request. The simulator retains the original restitution and recomputes outgoing flight after each impact. The timing check uses the observation before any intervention. The later flight information remains assisted.

## Interpretation

The wrong blade on the opening preserved the total pair count while exchanging three wins for three losses. Replacing just the first forecast time cost four flexible second hits and eight pairs. Targeting a level face gained one pair on net but displaced eight longer runs, six from release 73602. Fixing the lift calculation at .8 gained two longer runs, both on 73603. These small, clustered results give no basis for selecting a new restitution prior. Test direct actions that keep useful upward motion across a range of plausible contact times while controlling shaft drift. Keep a shared nominal response as a control.

Moving from the midpoint to nominal frequency displaced one pair and two longer runs on 73603. Holding the joint response fixed as well displaced four more pairs on 73603 and one longer run on 73607. The common model had 16 median measured reversals, 16.7°/s median speed and 576 s⁻² jerk per speed. The matched model had 15, 17.0 and 533. Both ended near ready on 19/48. CL736 early had 12 reversals, 13.5°/s and 659 s⁻², ending near ready on 20/48. The solver does not resolve the motion cost.

No preregistered screen, fresh releases, deployed learning, native table test or physical validation. The supplied solver exceeds parts of the recorded movement envelope. These controls do not justify changes to the real arm.

## Reproduction

Use the CL737 environment with the pinned public real-bouncing Git object, SciPy 1.18.1 and Node. The final run used 82.53 Python CPU seconds excluding Node.

```sh
export OPENBLAS_NUM_THREADS=1
python -m scripts.continual.assumed_response
python -m pytest -q tests/test_assumed_response.py
```
