# CL359 · A one-cycle improvement did not survive sustained play

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/live_warning.py) · [Replay](../../scripts/continual/live_warning_replay.py) · [Score](../../scripts/continual/live_warning_score.py) · [Results](results.json)

Run four complete players through the same 24 starts as CL349. Each applies the CL358 wrist correction once at the first CL357 warning on the active approach. Only the added channel uses camera readings delayed by three ticks. The original camera readout, active motor, public outcomes and opponent stay on their prior schedules. The new channel is a designed intervention learned from simulation comparisons. It is experimental and partly task specific.

On the third consecutive visible outbound packet, estimate where the ball would descend to table height under free flight. Use .68 m as the desired depth and .30 m as an approximate effect of one .32 adjustment. The resulting lesson votes for the next adjustment. Three prior votes at the original setting regularize the estimate. Both latest and accumulated receive identical first instructions and change the next dose after a single observation. Each retains the existing CL349 table learner. The frozen control keeps the optical prior and applies a fixed dose.

| Player | Total | Median | Immediate losses | Best | Six-game totals |
|---|---:|---:|---:|---:|---|
| CL349 center | 55 | 2 | 6 | 12 | 26, 10, 10, 9 |
| CL349 center frozen | 51 | 1.5 | 6 | 7 | 15, 13, 12, 11 |
| Fixed adjustment, online table | 41 | 1.5 | 7 | 5 | 12, 13, 9, 7 |
| Fixed adjustment, frozen table | 51 | 2 | 3 | 6 | 17, 10, 12, 12 |
| Accumulated depth feedback | 16 | 0 | 16 | 4 | 14, 0, 1, 1 |
| Latest depth feedback | 51 | 2 | 4 | 5 | 14, 13, 17, 7 |

The fixed adjustment gained three openings and lost four vs CL349 center. Its frozen counterpart gained four and lost one vs frozen center, with no net return gain. Latest feedback gained four openings and lost one against fixed online, gained 2 and 8 returns in the two halves, and kept a gain of five removing the largest improvement. It tied the new frozen control in total. Accumulated feedback saw 26 departures after 27 warnings. A large optical revision on the last offer of game six shifted the table estimate. The earlier difference in actions exposed different later inputs. See [the single-write counterfactual](../cl360_one_observation/README.md) before attributing the collapse to averaging depth lessons.

**Stop the fixed adjustment as a general improvement and reject the accumulated update combination.** The best two new players both scored 51. Latest remains a useful recent-experience control. CL349 remains the center baseline. This comparison used historical development launches and changed the motor relative to CL358. The earlier branch finding did not establish that the wrist action would help a different motor or a full game.

All 96 game results and every command were reissued and independently replayed. Frozen carried three returns through one opponent miss and latest carried two. Replacement serves added zero. The other roles had no opponent misses. Under concurrent load policy p99 ranged from 1.74 to 3.89 ms with nine individual deadline misses across the four runs. Camera-inclusive p99 was 45–71 ms, well above the control period. Worker CPU 1,123.55 seconds.

In a scratch checkout under CL161 settings run `python -m scripts.continual.native_batch MODULE 0 1 2 3` for `live_warning` then `live_warning_replay`. Verify with `python -m scripts.continual.live_warning_score`.
