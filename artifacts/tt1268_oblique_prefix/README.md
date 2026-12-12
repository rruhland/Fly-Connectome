# Same pregame motor on eight shared-camera starts

The [TT1265 paired tracker](../../scripts/experimental/tt1265_oblique.py) earned **21/24** possible returns compared with **17/24** for the [TT1170](../tt1170_shared_streaks/README.md) original on these historical prefixes. Two starts improved and six tied. Seven reached the three-return cutoff, up from five. Launch 7439 still ended with zero.

| Historical launch | TT1170 first three | Revised first three |
|---|---:|---:|
| 5591 | 0 | 3 |
| 12188 | 3 | 3 |
| 11025 | 3 | 3 |
| 6014 | 2 | 3 |
| 7656 | 3 | 3 |
| 7439 | 0 | 0 |
| 10771 | 3 | 3 |
| 15737 | 3 | 3 |

For each start, the [runner](../../scripts/experimental/tt1268_oblique_prefix.py) restored the motor memory from immediately before the original TT1170 game. A revised run retained public feedback during that game only. This controls pregame learning even though the original player continued beyond three returns on five starts. Each deployment used the same corrected paddle, 134° mount, TT1110 orientation, synchronized 30 Hz left and wrist RGB, 60 Hz control and TT478 partner. Only the evaluator logged native ball state after the command.

The [first comparison](../tt1266_oblique_pilot/README.md) instead carried each player's learning through four-return cutoffs on a different deck. This follow-up was chosen after seeing that first result. Both panels are small development checks with many scores at the ceiling. They cannot determine complete streak lengths.

The [review](summary.json) checks the [protocol](protocol.json), source hashes, individual motor digests, deck, opening events through the first playable delivery, commands, public awards and termination. It uses the archived control counts and truncates each to three. To check the records, run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1268_oblique_prefix review
taskset -c 4 .venv/bin/python -m pytest -q tests/test_tt1265_oblique.py
```
