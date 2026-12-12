# TT1752 · Four returns to table play after paddle drops

**One live player reproduced 304 drop commands and 1,081 table commands exactly.** It alternated the first four [TT1750](../tt1750_changed_contact/README.md) drops using the displacement estimate and wider speed range with four historical mixed games from [TT1296](../tt1296_shared_revisit/README.md). Each drop earned three consecutive rises. Table scores stayed at 1, 1, 1 and 3.

Both tasks were rendered again on the corrected hybrid rig. Drop RGB digests, actions and event records matched the standalone trials. The table games matched the original no-switch control digests, including commands, camera digests, events, placements and learned table states. The receipt checks link each run to the earlier independent command reissue. No additional native replay was required to establish the identity of the recorded trajectories.

The player keeps its table memory between games and a separate fixed rebound estimate across switches. Each task receives its own reset scene, pose and supplied objective. Table play uses its ordinary actuator configuration. This tests retention through explicit mode changes under those conditions. All starts were reused, and the player gained no table returns.

[Plan](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1752_alternating_revisit.py) · [Reproduction](../tt1750_changed_contact/README.md)
