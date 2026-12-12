# Fresh table-tennis starts with the shared camera

The [public CameraPlayer](../../scripts/experimental/so101_shared_camera.py) used the same 134° wrist lens, 53.23 g opaque assembly and longer paddle neck as the [two-task test](../tt1059_shared_calibration/README.md). Its orientation was learned from 102 synchronized pairs on eight earlier table-tennis sequences in [TT1110](../tt1110_common_body/summary.json). The separate orientation evaluation found an error of 0.035°. The mount and learned orientation remained unchanged during both deployments.

| Measured launch | Partner requests | Wrist only | Left plus wrist |
|---|---|---:|---:|
| 5591 | Compact | 0 | 0 |
| 12188 | Lateral | 1 | 5 |
| 11025 | Compact | 1 | 4 |
| 6014 | Lateral | 0 | 2 |
| 7656 | Compact | — | 13 |
| 7439 | Lateral | — | 0 |
| 10771 | Compact | — | [20](hybrid-06.json.gz) |
| 15737 | Lateral | — | 4 |

The first four assignments are paired. Wrist-only earned two returns, median 0.5. Adding the fixed left camera yielded eleven, median 3. The [predeclared stop rule](protocol.json) ends each condition separately if the first four have median below two or three or more zeros. The wrist-only condition stopped. Dashes are unplayed games.

With left plus wrist, all eight starts produced **48 returns**, median **4**, two zeros. Every streak was a single point. The four compact assignments contributed 37 returns, including 13 and 20 on the final two compact starts. The four lateral assignments contributed 11. Five of eight paired-camera points ended on the arm's own half. These are descriptive counts from a small set of different starts.

Each player started from the identical TT937 motor and retained motor learning between games. Its inputs were synchronized native RGB at 30 Hz, encoders, the reference at 60 Hz and public return and fault events. Wrist-only received no exterior images during the games. The original public monocular tracker was used. The player received no shot labels, physical ball state or contact timing. The evaluator recorded those separately. Both players used the table goal throughout. Their bouncing memory remained unchanged.

The [TT1126 registry](../../scripts/experimental/tt1126_wrist_fresh.py) supplied 2,401 source files and the underlying TT562 allocator added 84 earlier stock files. The allocator reserved eight new measured assignments and sixteen continuation serves with seed 11701212. Compact and lateral requests alternate by assignment. An opening serve earns zero. The TT462 count carries through any partner miss, and ends only on the arm's own missed delivery. There is no score limit.

This small panel uses the TT478 simulated partner. It does not measure performance against a human or isolate the effect of widening the field of view. The [57° study](../tt1054_wrist_streaks/README.md) differs in assembly, optical adaptation and assignments.

[Source registry](sources.json.gz) · [Public player runner](../../scripts/experimental/tt1170_shared_streaks.py) · [Independent checks](../tt1171_shared_witness/README.md)

## Run and check

Run from the repository root, using the saved protocol, feed data and checkpoints. The runner validates and skips completed games.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1170_shared_streaks run --core 3
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1171_shared_witness run
taskset -c 3 .venv/bin/python -m scripts.experimental.tt1171_shared_witness report
```
