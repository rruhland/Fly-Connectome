# CL630 · Two kinds of table memory on an immediate simulated drop

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/drop_components.py) · [Audit](../../scripts/continual/drop_components_score.py) · [Results](results.json) · [Disconnected timing](../../scripts/continual/drop_components_timing.py) · [Timing evidence](timing.json) · [Tests](../../tests/test_drop_components.py)

Run the same four [CL628](../cl628_drop_feedback/README.md) releases, with their ordinary drive interface, changed cameras, mount and dynamics. The original score was already known. Cross two parts of the [CL603](../cl603_range_cross/README.md) controller. Every drop begins with no previous bounce attempts. Each moving arm gets its own evolving sensor readings. A and B use one calibrated gripper and external camera pair, C and D use a second pair, each camera at 30 Hz.

* The [joint inverse](../../scripts/continual/achieved_motion.py) learns from the arm's movements how commands relate to future joint positions and velocities. Restore the table fit or start with only its default prior. Both update during the drop. Frozen restores the table fit and skips these updates.
* The [vertical response](../cl588_gravity_axis/README.md) uses the slope relating incoming ball speed along gravity to paddle speed on 221 successful table returns, discarding the mean action. Shuffle the observed paddle speeds within each source group before refitting for the control. The shared lateral response and other inherited knowledge remain, even with both ablations.

| Consecutive qualifying flights | A | B | C | D | Sum |
|---|---:|---:|---:|---:|---:|
| Intact, updating | 9 | 9 | 8 | 14 | 40 |
| Empty joint inverse | 7 | 9 | 4 | 8 | 28 |
| Shuffled vertical response | 4 | 5 | 4 | 7 | 20 |
| Both ablations | 4 | 5 | 3 | 6 | 18 |
| Intact, frozen inverse | 9 | 9 | 8 | 15 | 41 |
| Earlier explicit target | 3 | 3 | 3 | 4 | 13 |
| Stationary after alignment | 2 | 2 | 2 | 2 | 8 |

**The vertical association helped with either starting inverse.** Keeping the pairing gained 20 flights with the table inverse and 10 with the empty inverse. Every comparison was positive. Shuffling also reduces response magnitude, so this cannot distinguish an appropriate constant effort from sensitivity to incoming speed. The task still has a suitable starting posture, gravity direction, surveyed tool, assumed near-rest release, forecast clock and designed extra lateral steering. The intact arm has no explicit bounce height or destination. The assisted arm differs in more than targeting.

**The joint memory benefit depended on the ball response.** With the intact association, starting from table experience gained 12. With shuffled pairing the gain shrank to two, both on the second rig. The differences of those effects by drop were 2, 0, 3 and 5. Continued joint updates tied frozen on three and lost one on D. Keep the table priors as a benchmark. The update rule failed the promotion screen.

Qualifying flight counts can diverge from time aloft. Both ablations on A ran for 359 ticks and achieved just four. The intact controller ran for 206 ticks and achieved nine. On C the shuffled and double ablations had five and six scored flight events but gaps in sequence limited credit to four and three. No intact trial hit the six-second limit. All four intact command and event tapes matched ordinary CL628 exactly. The verifier masked current write-time encoders, confirmed common histories up to command divergence, checked the table fit and model updates, and independently counted each record.

## When could learning affect the real motion?

Changing the joint prior or vertical pairing changed every first moving command on tick 10. Updating the inverse first changed writes relative to frozen at ticks 104, 98, 80 and 160. The earlier knowledge can influence a first drop immediately. This form of online adaptation only changed later rebounds. Intact velocity slopes were −.05230 and shuffled −.00355. A matched-effort comparison under changes in incoming speed is still needed.

The first three packets used for motion each had a paired position on A and B. The first velocity also uses the preceding, monocular position as its difference seed. All three packets were external only on C and D, failing the [early stereo check](../cl607_first_stereo/README.md). Relative to stationary, detectable two-count motion led first impact by 39.58, 2.08 and 31.25 ms on B, C and D. No such separation was detected on A before impact. Track expiry suppressed further writes on B at tick 254 for intact, 192 for empty, and on A at 60 for stationary.

The [CL600](../cl600_side_rehearsal/README.md) disconnected controller reproduced all proposals up to expiry or end using recorded packets, including the simulation's projected positions. All 32 simulated stalls stopped on the affected step. All eight late encoder cases stopped before motion. With measured compute on this host and modeled 2 ms bus time, 35 of 40 repeats completed. All five repeats of updating B stopped at the same last-tick expiry. The highest motor time in these repeats was 3.40 ms and least remaining slack was 1.27 ms. These file-only checks exclude image formation, range estimation, processing delays outside the packet model and physical transport. They do not cancel the simulation timing and visibility concerns. No hardware access. Follow the [separate protocol](../so101_first_drop/REAL_TRIAL.md).

Use CL524 settings with the same private profile. Run `python -m scripts.continual.native_batch drop_components 0 1 2 3`, `python -m scripts.continual.drop_components_score` and `python -m scripts.continual.drop_components_timing`. Primary implementation and verification. Recorded CPU time 698.10 s plus 3.11 s for disconnected timing.
