# CL225 · Better first earned shots, mixed full rallies

[Protocol](PROTOCOL.md) · [Standalone player](EXPORT.md) · [Live adapter](../../scripts/continual/arrival_games.py) · [Verification](../../scripts/continual/arrival_audit.py) · [Panel A](panel-0/results.json) · [Panel B](panel-1/results.json) · [Failure analysis](limits.json)

**Hold the new player at development.** In two runs of 16 complete games the online player made 62 returns, versus 59 with the same camera model frozen and 57 from the [original CL163 stock reference](../cl163_pan_games/README.md). The pooled median rose from 1 to 2. The within-panel medians stayed at 2 and 1. The second panel missed the advancement criterion. Four immediate failures across 32 starts remain. The unchanged opening player determines those.

| Panel | Player | Total | Median | Zeros | Longest | First five total | Opponent replies |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Original | 28 | 2 | 1 | 4 | 8 | 28/28 |
| A | Frozen | 35 | 1.5 | 1 | 8 | 17 | 35/35 |
| A | Online | 38 | 2 | 1 | 4 | 12 | 38/38 |
| B | Original | 29 | 1 | 3 | 11 | 5 | 29/29 |
| B | Frozen | 24 | 1 | 3 | 4 | 8 | 24/24 |
| B | Online | 24 | 1 | 3 | 4 | 7 | 24/24 |

Comparison uses two fixed external cameras and the 92 mm grip on the stand. The passive wrist image at launch does not control this player. At the first credited incoming cue select one adapted movement and issue bounded joint commands. Update a six-output camera residual from the subsequent track. All players share the opening. The online observer starts each panel with 103 examples and continues through every start. Its counts at four-game boundaries were 103 → 111 → 126 → 132 → 141 on A and 103 → 107 → 117 → 123 → 127 on B. Verify those checkpoints by reconstructing from the entire optical stream. Reissue every command in native physics. Actual shot decisions and observer states agreed. No rollout at execution. All 64 new games ended in an arm fault. The 32 reference games were already available.

### Where the difference arose

At the first differing command against frozen, online rescued four balls on A and one on B and displaced zero. All four A gains used the same source path as frozen and changed a contact into a legal return. On B, launch 12087 changed source path and gained a contact. Except for 9445, these launches also gained in CL224. They are overlapping evidence. Later opponent responses can erase gains. Dropping the most favorable paired start leaves zero and −2 total returns over frozen. Against stock, online improved nine starts and shortened three on A, improved four and shortened two on B. On 12087 both stock and online earned the first reply after the opening. Stock reached 11, online ended at 2. The nine-return deficit on that game is larger than B's total shortfall. Keep the whole roster.

| Player | First earned legal / touches / chances | Later legal / touches / chances |
|---|---:|---:|
| Original | 14 / 22 / 28 | 15 / 19 / 29 |
| Frozen | 14 / 25 / 28 | 17 / 25 / 31 |
| Online | 19 / 25 / 28 | 15 / 24 / 34 |

On later online shots ten balls went untouched, four left without forward motion and five left forward without becoming legal. Median lead fell from ten ticks on first earned inputs to eight on later inputs. Later situations differ across players. [CL226](../cl226_arrival_writes/README.md) isolates past measurements on the common first inputs. [CL227](../cl227_successors/PROTOCOL.md) takes the actual later online inputs back to a matched test.

### Opponent and observation checks

The online stream saw 62/62 physical replies. One used a later opponent option. All 62 had a recorded reach certificate from one of three historical atlases. Those certificates describe the opponent sampler. They do not establish that this exact assembly has enough travel to return every shot. The opponent changed at least two measured properties together 45 times and did so on two successive transitions 20 times. Spin vectors changed by at least 20 rad/s on 34 transitions. Thresholds are from [CL213](../../scripts/continual/delivery_audit.py). Online bounce width spanned −0.419 to +0.483 m, depth 0.375 to 1.249 m, post-bounce longitudinal pace 2.34 to 5.06 m/s, angle −18.9° to 16.1° and recorded receive-line height 0.770 to 1.232 m. No claim of 99% population reliability from this sample.

The 60 Hz interface includes propagated estimates between 30 Hz exposures. Thirty online cues and 33 subsequent labels fell on odd ticks. Even ticks do not guarantee a fresh accepted fit either. None of the 62 eligible movements fell back, all received labels and the smallest interval from label to actual racket contact was 18.75 ms. The frozen comparison had a minimum of 25 ms. The independent replay uses simulator state for grading only.

### Reproduce

Use the CL161 environment. Run the following in order from the repository root for each panel, starting with 0. Existing games and replays are skipped. Panel 1 requires the verified decision from panel 0. The dedicated batch wrapper assigns separate CPU cores to the two players and two replay workers. Panel A used the original batch scheduler with CPU affinity adjusted during execution. Panel B used the wrapper. Scheduling does not change game order or memory.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
for panel in 0 1; do
    .venv/bin/python -m scripts.continual.arrival_batch "$panel"
    .venv/bin/python -m scripts.continual.arrival_audit "$panel"
done
.venv/bin/python -m scripts.continual.arrival_limits
```

Play, replay and verification used 334.24 and 252.97 reported worker CPU seconds. Generating a new audit changes the measured CPU metadata and thus its hash. For read-only rechecking use the report functions or the tests.
