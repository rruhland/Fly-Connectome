# Eight new starts with only the moving wrist camera

The [calibrated wrist tracker](../tt1124_wrist_transfer/README.md) and [TT937 online motor](../tt937_public_player/README.md) earned **52 legal returns** on eight new measured starts against the standard TT478 partner. Median streak length was **3.5**. Every start earned at least one return. The [longest](wrist-04.json.gz) earned 20 on one uninterrupted point.

| Start | Release | Opponent requests | Returns | Ending |
|---|---:|---|---:|---|
| 1 | 11574 | Compact | 3 | Ball hit camera support |
| 2 | 11865 | Lateral | 11 | Long |
| 3 | 4829 | Compact | 2 | Own half |
| 4 | 11243 | Lateral | 1 | Own half |
| 5 | 14294 | Compact | 20 | Own half after net |
| 6 | 12532 | Lateral | 2 | Own half after net |
| 7 | 9958 | Compact | 4 | Own half |
| 8 | 13583 | Lateral | 9 | Own half after net |

The first four starts had median 2.5 with no immediate failures. The [registered rule](protocol.json) would have stopped at median below two or at least three zeros after those four. All eight played to an actual arm fault. Each streak occupied a single point, each legal arm return drew a reply and opening feeds scored zero.

The blade contacted the ball on all 60 opponent deliveries, including each ending. Six final shots bounced on the arm's own half, three after net contact. The first point ended after a blade touch when the ball struck the simulated camera support `tt29_camera_foot`. These faults leave a substantial gap to the fixed-camera results. The [historical TT1054 wrist panel](../tt1054_wrist_streaks/README.md) had median two and three zeros on different starts. The difference between these two small panels cannot establish the effect of changing vision.

## What carried over

The standard TT905 allocator drew eight starts and 16 possible continuations. Its exclusion search was expanded to include four-digit experiment plans. The [supplied list](sources.json.gz) records 2,396 files. TT562 also scanned 84 historical stock games internally. The [registry audit](../tt1127_wrist_registry/summary.json) accounts for those additional files and reproduces the entire assigned deck from all 2,480 exclusions. The 24 release fingerprints are distinct and disjoint from TT905 and TT1054. The player received no release ID or launch conditions. It began with the original TT937 before-confirmation motor state and continued learning from the public scoreboard throughout the eight starts.

The only image in play was a native 384 × 288 wrist exposure at 30 Hz on the original TT1054 57° mount. [TT1123](../../scripts/experimental/tt1123_wrist_phase.py) used capture-time encoders and earlier optical calibration. The previous training used stereo observations, including TT1051 orientation and descent calibration. All optical coefficients and motor rules were fixed before enrollment. The motor acted at 60 Hz. This is a simulated, standard-opponent pilot. The original adjacent jaw and blade [overlap](../tt1063_bounce_replay/README.md) remains. No physical build or full CAD clearance is implied.

[Protocol](protocol.json) · [Scores and verification hashes](summary.json) · [Runner](../../scripts/experimental/tt1126_wrist_fresh.py) · [Command replay for 20](replay-wrist-04.json) · [Tests](../../tests/test_tt1126_wrist_fresh.py)

The TT1054 witness uses a second native court and reissues commands without the player. It checks measured serves, opponent requests, placements, native contact ownership, event hashes and legal counts. The run and verify stages resume existing records. Use report to check all records and rebuild the summary.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1126_wrist_fresh report
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1120_wrist.py tests/test_tt1126_wrist_fresh.py
```
