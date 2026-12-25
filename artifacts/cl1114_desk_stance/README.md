# CL1114 · Removing visual alignment eliminated all seven available pairs

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/desk_stance.py) · [Actuator](../../scripts/continual/desk_stance.cjs) · [Results](results.json) · [Tests](../../tests/test_desk_stance.py)

Reconstruct the entire earlier CL1096 history for each release. In the current 30-step preparation use the original coordinated return to either the visually aligned reference or neutral. The original estimated alignment reached the limit of −11 counts on each pitch axis. Neutral gains 11 upward counts per axis within the same absolute limits, leaving the tool at its original mount angle. Preserve every other aspect of the setup, including previous disturbance history, release, grip and timing. The blade and ball evolve through each changed transition.

| CL1096 with CL1113 individual increments | Original alignment | Neutral |
|---|---:|---:|
| Chosen movement, active seconds / pairs of 32 | 24 / 5 | 18 / 0 |
| Chosen movement, active seconds / pairs on later 16 | 11 / 1 | 9 / 0 |
| Available seconds / pairs among 512 movements per start | 26 / 7 | 22 / 0 |
| Available pairs with a further touch | 3 | 0 |

All seven lost opportunities came on fast and rigid. Neither slow nor mixed gained any. The full prefix matched the measured encoder and physical events on every original release. Recomputed success counts matched CL1113 for every aligned branch. Replayed selected motions and witnesses directly in the original apparatus. The first run stopped while encoding a NumPy scalar on the neutral branch. The completed run converts scalar values for JSON.

**Keep visual alignment.** The candidate bank was learned on aligned practice, so this checks the same rate requests on another starting posture. An independently trained neutral player could make different choices. The recorded permission times were imposed on both branches, with six unchanged denials. Images, later stop decisions and real hardware behavior remain untested. These are conditional simulations.

Run `python -m scripts.continual.desk_stance` after CL1113. Recorded CPU 175.57 s for the completed calculation.
