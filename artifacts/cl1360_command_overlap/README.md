# CL1360 · A gap in what hardware recordings can validate

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/command_overlap.py) · [Results](results.json)

**All 32 simulated drops from CL1358 used a command sequence outside the range recorded on the physical arm.** Measure net requested travel in three exchanges, about 100 ms, per pitch axis. Start each active interval at rest relative to the initial reference. Include large opening writes in the 18 public Desk 65 trajectories. The observed ranges in encoder counts were shoulder −16 to +16, elbow −25 to +23 and wrist −33 to +23. Count overlap on commanded pitch only. No claim that those are physical limits.

| CL1358 controller | Activated | Intervals outside | Shoulder / elbow / wrist | Outside in first three | Near a recorded movement |
|---|---:|---:|---:|---:|---:|
| Correction | 32 | 151 / 719 | 150 / 1 / 0 | 17 drops | 130 / 639 |
| Parent | 31 | 137 / 690 | 137 / 0 / 0 | 13 drops | 132 / 610 |

A near match requires a nonstationary sequence of three requested increments at most two counts apart for each axis at each step. Most simulated movements lack this support. Using only the later eight records increases out-of-range intervals with the correction to 223, including 83 involving the wrist.

### Why extrapolation matters

Construct a hypothetical internal reference that delays any travel beyond the recorded three-exchange range until a later step. Verify it preserves every reference on all 18 recorded movements. This gives exactly the same predicted trajectories as the original actuator on those inputs, including its existing errors. On the [CL1357 screen](../cl1357_residual_motion/README.md), start from the same activation and command tapes. Alter only what reaches the simulated actuator after the cut. Half strength averages the two references. A real arm could behave differently from either.

| Motor, 91 active of 96 | Original hits / pairs | Half | Full |
|---|---:|---:|---:|
| CL1335 | 74 / 14 | 71 / 13 | 69 / 13 |
| CL1345 | 73 / 12 | 75 / 12 | 70 / 10 |
| CL1357 | 76 / 12 | 74 / 12 | 71 / 12 |

The altered actuator changed all 91 CL1357 reference sequences. At full strength six powered hits were lost and one gained. The short-drop score went from 18 to 15. This is an extrapolation diagnostic on archived commands. It cannot show that this saturation happens on hardware. [CL1361](../cl1361_supported_motor/README.md) tests learning within the observed region.

Run `python -m scripts.continual.command_overlap`. CPU 6.45 s.
