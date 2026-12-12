# Half of twelve losses lacked a successful action in the tested set

On all 25 earned [TT1507](../tt1507_new_target/README.md) approaches, [TT1504](../tt1504_coverage/README.md) reissued the ordinary native prefix, checked the original outcome and separation velocity when touched, then tried 76 stored movements and 64 camera-conditioned motor settings. We held the opponent and arrival fixed. This is a historical diagnostic after the fresh games. No player reads physical snapshots.

| Launch ending in failure | Reply number | Onset category | Successful stored movements / 76 | Joint settings / 32 | Wrist feedback / 32 |
|---|---:|---|---:|---:|---:|
| 12733 | 2 | other | 0 | 0 | 0 |
| 13341 | 2 | other | 0 | 1 | 1 |
| 10825 | 2 | other | 0 | 0 | 0 |
| 14025 | 2 | fast left | 6 | 0 | 1 |
| 12399 | 2 | other | 0 | 0 | 0 |
| 9267 | 1 | other | 5 | 5 | 4 |
| 7169 | 1 | fast right | 22 | 14 | 15 |
| 5097 | 5 | other | 0 | 0 | 0 |
| 10022 | 2 | fast right | 0 | 0 | 0 |
| 3584 | 3 | other | 3 | 0 | 0 |
| 11125 | 1 | fast right | 0 | 0 | 0 |
| 7204 | 2 | other | 1 | 1 | 0 |

The only live intervention, on 11125, addressed a shot with zero successful variants. The ordinary player never touched it or the final reply on 5097. The other ten losses involved contact. For 7169, 51 variants worked and the readout retained the ordinary stroke. This is a useful case for testing why learning declined to act. The current fast-wing labels use projected lateral displacement and forward velocity at onset. They do not measure the magnitude of a switch from the last arrival.

Removing the restriction to fast wings in isolated practice reduced 13 awards to 12 for each of the three paired policies. None saved a fault and each displaced a prior win. The single most successful earlier target and compensated wrist setting scored three and five respectively. Even perfect knowledge of this action set and permission to keep previous wins would give only 19 of 25 on the original follow-ups. Subsequent arrivals would change in an actual game. The missing six may be recoverable with other movements.

[Protocol](protocol.json) · [Outcomes](summary.json) · [Native states for training](cuts.npz) · [Runner](../../scripts/experimental/tt1508_all_replies.py)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1508_all_replies run 1
```
