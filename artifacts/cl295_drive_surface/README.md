# CL295 · Knowing the table early matters more than knowing the drive early

[Protocol](PROTOCOL.md) · [Command generator](../../scripts/continual/drive_surface.py) · [Trials](../../scripts/continual/drive_surface_trials.py) · [Scores](results.json)

Use the same 40 development arrivals for each physical condition. The arm receives either its standard drive or a reduction to 80% in five motor gains, damping and force limits together with two ticks of delay. Independently set table damping to 24 or 65. Supply the corresponding program to diagnose the value of evidence timing. The table choice engages a fixed calibrated optical correction and extra drive. The arm choice advances reference tracking by three commands. When revising the choice at command seven, preserve commands in the delivery queue and respect rate limits.

| Information supplied | Regular | Table only | Arm only | Both | Both by group |
|---|---:|---:|---:|---:|---|
| None | 30 | 5 | 10 | 3 | 2, 1, 0 |
| Table | 30 | 18 | 10 | 5 | 3, 2, 0 |
| Drive | 30 | 5 | 20 | 1 | 1, 0, 0 |
| Both at cue | 30 | 18 | 20 | 11 | 4, 3, 4 |
| Drive after six | 30 | 18 | 20 | 11 | 4, 3, 4 |
| Table after six | 30 | 15 | 20 | 10 | 4, 2, 4 |
| Both after six | 30 | 15 | 20 | 10 | 4, 2, 4 |
| Start with wrong table then correct | 26 | 15 | 16 | 10 | 4, 2, 4 |

There were 25, 8, 15 and 5 stable returns with both settings supplied at the cue. Although 18/40 arrivals had at least one pair of initially different commands due to the drive lead, reversing the initial drive decision and correcting it after six changed no nominal or stable award on the correct table path. The surface channel does have a reason to remember.

This provides an opportunity for early joint feedback to signal a learned association with a table setting, without needing to assume that the settings change together. Arm changes began at the cue. Sensor history is archived and could change with occlusion in a live game. Every measured flight label preceded nominal contact by at least .625 control ticks to rounding. All normal reference awards reproduced. Only the true initial joint reading replaces diagnostic trace row zero.

Run drive_surface_trials separately for 0, 1, 2 and 3, then drive_surface_score in scripts.continual under CL161 settings. The 2,822 native branches used 85.25 worker CPU seconds. All supplied conditions and diagnostic branches stay outside the learner.
