# CL1380 · Moving the release changes reach and leverage

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/release_leverage.py) · [Data](results.json)

Keep the commands and preceding camera history of [CL1368 online](../cl1368_surface_feedback/README.md) and [CL1377 neutral](../cl1377_rebound_play/README.md). Translate the simulated ball along world y at the physics fork, preserving its velocity and spin. Delay the three pitch axes together from activation by zero, one or two 30 Hz exchanges. Keep permission, stop, reference and change limits. Verify the unedited trajectories and two branch edits against independent replay. The delayed commands are experiments, never issued by the player.

| Consecutive powered hits after first contact, 32 offers each | −45 mm | −30 | −15 | Original | +15 | +30 | +45 |
|---|---|---|---|---|---|---|---|
| Short | 12 | 15 | 18 | 19 | 20 | 20 | 15 |
| Short, delay one | 10 | 10 | 11 | 12 | 12 | 12 | 9 |
| Short, delay two | 2 | 5 | 7 | 7 | 7 | 7 | 6 |
| Changing material | 38 | 40 | 39 | 40 | 38 | 34 | 30 |
| Changing, delay one | 28 | 30 | 34 | 36 | 34 | 32 | 27 |
| Changing, delay two | 10 | 16 | 19 | 20 | 19 | 18 | 15 |

One missed activation each remains zero. +15 mm increased median lift speed at common second contacts by 11.8 and 8.6 mm/s while increasing radius by 13.1 and 10.3 mm. Third contacts gained/lost 2/3 and 1/3. No offset got a pair on short releases. Even individual hindsight without delay gave only 22 and 43 hits. The weak .54 group dropped from five wins at original location to zero at every location after one exchange of delay. Prioritize timing. No recommendation to move a physical release.

Run `python -m scripts.continual.release_leverage`. CPU .27 seconds excluding builds.
