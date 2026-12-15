# CL278 · Learning two simultaneous changes to the game

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/joint_changes.py) · [Native interventions](../../scripts/continual/joint_trials.py) · [Scores](results.json) · [Replication](../cl279_joint_repeat/README.md)

Change the table damping from 24 to 65 and twist the physical blade attachment by ±.13 rad. No combined practice. The player adapts to the unknown table with the [CL262](../cl262_surface_memory/README.md) estimate of vertical and forward rebound from optical errors. It separately updates the [CL246](../cl246_tool_memory/README.md) belief over mount changes using faults and the side of legal landings. It adds a wrist adjustment to the adapted movement. Each player updates from its own chosen action only. The informed control receives a counter-rotation choice. The other players never receive the setting. Every condition and sign starts with empty adaptation memory.

Twenty-eight first replies on different launches, in two disjoint groups. Each sign reuses those shots. Same public cue and incoming estimates for all players within a table setting, from the recorded stereo tracks. Each historical state is restored before changing the table and racket. This does not measure the sense of a changed mount through rerendered images, the earlier opening or a complete rally. The camera update preceded each recorded nominal contact by at least 1.5 controls to rounding. All regular baseline and muted surface-only checks matched. Chosen nominal awards determine later writes. Stability separately requires both ±1 mm checks.

| Player | Both changes A / 30 | B / 26 | Stable / 56 | First five per sign and group / 20 | Regular / 28 | Table only / 28 | Mount only / 56 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 16 | 12 | 16 | 10 | 22 | 11 | 43 |
| No adaptation | 2 | 3 | 0 | 1 | 22 | 4 | 36 |
| Surface only | 11 | 9 | 10 | 6 | 22 | 14 | 38 |
| Mount only | 1 | 3 | 0 | 1 | 22 | 2 | 43 |
| Cold symmetric tool model | 17 | 11 | 14 | 10 | 22 | 9 | 43 |
| Write on wins only | 4 | 7 | 4 | 1 | 22 | 6 | 44 |
| Write on faults only | 11 | 11 | 10 | 8 | 22 | 14 | 39 |
| Informed counter-rotation | 16 | 12 | 15 | 8 | 22 | 14 | 45 |
| Always drive plus mount | 10 | 7 | 3 | 6 | 18 | 8 | 34 |

**The combined learner gained eight returns over surface alone with zero displacements under the simultaneous changes.** Dropping both signs of the most favorable launch leaves +7. Relative to no adaptation there were 24 saves and one loss. Removing either feedback class hurt in both groups. These are restrictions on all updates associated with that outcome, including pre-contact measurements. The test cannot isolate whether the fault label itself taught a useful correction.

The simple symmetric belief model tied the nominal and early totals. It knows the direction of the effect and retains all practiced movements. No demonstrated acceleration from the learned tool response table. When the table alone changed the joint learner displaced some of the surface benefit, making 11 vs 14. Regular scores are from independent starts, with no retention test across a switch.

Run the joint_trials module in scripts.continual with 0, 1 and 2, then joint_score under CL161 settings. The first execution used 79.97 worker CPU seconds for 1,801 branches. The stored run is the repeat after extracting a common harness. One interrupted setup with an out-of-scope variable during that refactor produced no trials and is excluded.
