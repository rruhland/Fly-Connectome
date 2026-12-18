# CL505 · Outward releases expose an immediate handle collision

[Plan](PROTOCOL.md) · [Simulation](../../scripts/continual/scatter.py) · [Scoring](../../scripts/continual/scatter_score.py) · [Results](results.json) · [Tests](../../tests/test_scatter.py)

All four off-center benchmark drops begin 32 mm from the nominal center, with 64 mm/s outward motion and 260 mm release height. Each begins independently. The elevated view has nominal dynamics. The shifted gripper and external views come with CL460 changed body and object physics. Changes to sensing and dynamics are bundled. Each recording has an explicit release and release_index. The nested case field describes the inherited CL460 fixture before the release override.

| Consecutive flights | High +x | −x | +y | −y | Shifted +x | −x | +y | −y | Sum |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Updating table inverse | 6 | 7 | 3 | 0 | 6 | 7 | 4 | 0 | 33 |
| Frozen table inverse | 5 | 7 | 3 | 0 | 6 | 6 | 4 | 0 | 31 |
| Cold inverse | 3 | 4 | 3 | 0 | 5 | 5 | 3 | 0 | 23 |
| Stationary | 2 | 2 | 1 | 0 | 2 | 2 | 2 | 0 | 11 |
| Assisted targeting | 5 | 7 | 4 | 0 | 5 | 4 | 4 | 0 | 29 |

**Failed the active criterion.** Every controller, including stationary and explicitly assisted, hit the handle before the blade on −y. [CL506](../cl506_release_clearance/README.md) maps the contact boundary. The other six all exceeded stationary and reached three or more under the updating motor. The separate learning criterion passed against both controls. Online diverged from frozen on three trajectories at ticks 64, 58 and 32. It gained one flight on the first and third. No losses against either learning control. The first changes from cold occurred at tick 10 or 12. Cold retains the table-derived contact response. The unassisted comparison removes explicit lateral and rise targets. A starting configuration, level plane, flight physics and reciprocal response are still given. [CL508](../cl508_diagonal/README.md) tests replication.

The first post-initialization change was at tick 10 (166.7 ms) vs blade contact at 220.8–222.9 ms, leaving roughly 54–56 ms including actuator dynamics. The initial reference also rounds by a fraction of an encoder count. Every online simulated tick exceeded the full 16.67 ms wall deadline with rendering. Maximum per-run motor p99 was 11.07 ms. Minimum sampled blade to gripper gap across policies was about 2.54 mm. Verified all 40 tapes by command reissue, second native simulation and independent contact checks. No real hardware readiness claim.

Use [CL449 settings](../cl449_async_views/README.md), `python -m scripts.continual.native_batch scatter 0 1 2 3`, repeat with slots 4–7, then `python -m scripts.continual.scatter_score`. Primary, 361.64 worker CPU seconds and 72.75 plus 77.34 seconds elapsed.
