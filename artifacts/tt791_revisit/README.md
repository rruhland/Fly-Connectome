# Retention of earlier play after 72 complete games

For each historical roster, freeze the state earned immediately after its 24 games. Compare playing that same assignment list from the earlier state and from the state after TT786. Neither model updates during this evaluation. Every historical trajectory requires exact command reconstruction on the complete public history. Replay every disagreement live from launch.

| Revisited roster | Earlier median | Final median | Earlier total | Final total | New immediate failures |
|---|---:|---:|---:|---:|---:|
| [TT775](TT775.json) | 16.5 | 16.5 | 717 | 718 | 0 |
| [TT783](TT783.json) | 19 | 19 | 921 | 921 | 0 |

Only TT775 game 22 changed score between frozen checkpoints, from 43 to 44. Both frozen states scored 16 on game 15, which had scored six with the original online updates in progress. Two additional live trajectories sufficed. Replaying and checking the full comparison cost 94.3 CPU seconds. This demonstrates retention on the same arm, opponent and physics. It does not test retention across different skills or bodies.

[Protocol](protocol.json) · [Code](../../scripts/experimental/tt791_revisit.py). Run `python -m scripts.experimental.tt791_revisit 0` then `python -m scripts.experimental.tt791_resume`. The initial second-roster run rejected the first serve because the TT786 context redirected the TT783 assignment path. The [wrapper](../../scripts/experimental/tt791_resume.py) restores the original TT783 path inside that context. No assignment or trajectory changed.
