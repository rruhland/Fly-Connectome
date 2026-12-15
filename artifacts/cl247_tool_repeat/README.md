# CL247 · Repeat on 28 other launches and an intermediate angle

[Protocol](PROTOCOL.md) · [Capture and scoring](../../scripts/continual/tool_repeat.py) · [Results](results.json)

Keep [CL246](../cl246_tool_memory/README.md) unchanged. The blade physically turns ±.13 rad while wrist actions are still 0 and ±.16. The learner sees only the usual public ball forecast and chosen scoreboard feedback from earlier launches. All 62 earlier CL227 nominal movements replayed with matching approaches, legal and stability labels. Launches are disjoint from both CL246 and nominal practice. All native starting states passed the clearance guard.

| Controller | A legal / stable of 76 | B legal / stable of 48 | Final block on return to original sign A / B | Final block on return to neutral A / B |
|---|---:|---:|---:|---:|
| Unchanged or frozen | 38 / 31 | 22 / 17 | 11 / 4 | 14 / 8 |
| Full history | 53 / 42 | 30 / 22 | 9 / 4 | 14 / 7 |
| Cold symmetric model | 50 / 39 | 29 / 20 | 10 / 3 | 12 / 5 |
| Pooled practice | 51 / 41 | 30 / 21 | 10 / 4 | 14 / 5 |
| Wins only | 53 / 42 | 30 / 21 | 14 / 3 | 13 / 6 |
| Faults only | 38 / 32 | 23 / 18 | 10 / 4 | 14 / 8 |
| Binary only | 46 / 37 | 27 / 20 | 12 / 3 | 14 / 6 |
| Reset at switch | 53 / 42 | 30 / 22 | 14 / 5 | 12 / 8 |

**Cross-launch carry replicated under persistent changes.** Across both signs full saved 16 and lost one on A, saved eight and lost none on B. Removing the most favorable launch's score contribution left +10 and +5. The two signs repeat each input. These counts cover fixed historical states.

**Earlier practice did not reliably accelerate adaptation.** First five per sign totaled 6 and 7 vs 6 and 6 cold. Faults added no net wins over the wins-only learner. No replicated switch retention. On a completely unchanged tool full scored 27 and 14 vs unchanged 27 and 15. The original controller made 42/62 on these neutral inputs. Its earlier trajectories supplied the states, so the new controller's outcomes cannot be chained into streaks.

The capture also stored red blade silhouettes from the compact gripper RGB view at the exact decision states for a separate context experiment. This virtual view moves with the gripper. Its board and wiring are omitted. No wrist image influenced the results here.

Under CL161 settings use `python -m scripts.continual.tool_repeat 0`, repeat with 1 and 2, then omit the number for scoring. 1,188 branches, 60.44 worker CPU seconds. The initial capture cost another 59.03 CPU seconds. After explicitly closing the cached renderer to fix a shutdown warning, every array reproduced exactly.
