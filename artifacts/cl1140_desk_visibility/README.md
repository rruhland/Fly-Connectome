# CL1140 · A plain wall recovered starts on four flexible setups

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/desk_visibility.py) · [Audit](../../scripts/continual/desk_visibility_score.py) · [Results](results.json)

Reproduced the [CL1136](../cl1136_exit_transfer/README.md) zero-correction sessions exactly. All 11 missed starts had actual simulated ball contacts while commands stayed at their starting values. Eight lacked a usable stationary edge on at least one side of the ball. One had no descent evidence, one failed clearance and one broke wrist continuity. Repeated wrist images were present. The observer timestamps prevent them counting as fresh motion. The [CL996](../cl996_ready_view/README.md) tenth external packet warning caught eight misses including seven edge failures. It flagged zero of 21 successful starts at least 100 ms before release. Three of four held descents also had no warning. Good visibility cannot grant permission.

We changed the simulated wall above row 413 to matte light or muted blue. The original eye, camera noise, exposure, delays, detectors and action logic remain. The wall is setup assistance. The simulated background and finger shapes are simplified. One original ball, four unannounced replacements, three restored drops and a held descent on each installation. The initial collision earns no credit. Active lift requires upward blade speed above 50 mm/s and ball rise of at least 45 mm. A pair requires both the second and third contacts to qualify.

| Room | Starts / 32 | Active seconds | Pairs | Through fourth | All active | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Textured | 21 | 19 | 4 | 1 | 31 | 5 |
| Light | 28 | 25 | 6 | 1 | 39 | 6 |
| Blue | 29 | 25 | 5 | 2 | 36 | 7 |

Three first offers produced an active second under every condition. Median run one, best five, none reached eight. Three, two and three open traces respectively. No activations on the four held descents in any condition. After removing the best setup, light still gained three active seconds and four total active hits. It lost 113611. Blue also lost 113635. Both introduced preparation flags on 113617 and 113618. For light compared with original over matched durations, measured jerk per speed changed from 627 to 643 and rapid turns fell from 2.38 to 2.00/s. The operator cannot infer safety from this result. See [CL1141](../cl1141_wall_challenge/README.md) and the [new setups](../cl1142_clear_desk/README.md).

Run `python -m scripts.continual.native_batch desk_visibility 0 1 2 3` then `python -m scripts.continual.desk_visibility_score`. Generation 490.51 and replay 135.92 Python CPU seconds. An early run with the wrong renderer hook was stopped and discarded. The final runs patch the projected wall directly.
